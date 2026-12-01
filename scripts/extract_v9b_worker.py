#!/usr/bin/env python3
"""
v9b Stage 1 (2-GPU Sharded Worker):
Fast single-pass DEPTH-0.6 ONLY extraction across all 6 models (~9,800 prompts/model -> ~7-9 min on 2x A40).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import argparse
import gc
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoProcessor, AutoTokenizer

torch.set_num_threads(4)

WORK_DIR = Path(os.environ.get("WORK_DIR", "./work_v9b"))
HF_TOKEN = os.environ.get("HF_TOKEN") or (
    (WORK_DIR / ".hf_token").read_text(encoding="utf-8").strip()
    if (WORK_DIR / ".hf_token").exists()
    else None
)
DEPTH_FRAC = 0.60
PINNED_DATE_STRING = "26 Jul 2024"
MAX_USER_TOKENS = 448
MAX_SEQ_LENGTH = 512

SHARDS = {
    0: [
        ("gemma4_12b", "google/gemma-4-12B-it", True, "sdpa", 24),
        ("qwen3_4b", "Qwen/Qwen3-4B", False, "sdpa", 128),
        ("olmo3_7b", "allenai/Olmo-3-7B-Instruct", False, "sdpa", 128),
    ],
    1: [
        ("qwen35_9b", "Qwen/Qwen3.5-9B", True, "sdpa", 48),
        ("llama31_8b", "NousResearch/Meta-Llama-3.1-8B-Instruct", False, "sdpa", 128),
        ("gemma4_e4b", "google/gemma-4-E4B-it", True, "eager", 24),
    ],
}


def get_text_decoder_layers(model) -> tuple[nn.ModuleList, str]:
    for path, fn in [
        ("model.language_model.layers", lambda m: m.model.language_model.layers),
        ("model.language_model.model.layers", lambda m: m.model.language_model.model.layers),
        ("language_model.model.layers", lambda m: m.language_model.model.layers),
        ("model.layers", lambda m: m.model.layers),
    ]:
        try:
            layers = fn(model)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                return layers, path
        except AttributeError:
            continue
    raise RuntimeError(f"Could not locate decoder layers on {type(model)}")


def get_hidden_size(model) -> int:
    cfg = model.config
    return int(cfg.text_config.hidden_size) if hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size") else int(cfg.hidden_size)


def load_tok(repo_id: str):
    tok = AutoTokenizer.from_pretrained(repo_id, token=HF_TOKEN)
    if getattr(tok, "chat_template", None) is None:
        try:
            tok = getattr(AutoProcessor.from_pretrained(repo_id, token=HF_TOKEN), "tokenizer", tok)
        except Exception:
            pass
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    return tok


def cap_user_tokens(tok, text: str) -> str:
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= MAX_USER_TOKENS:
        return text
    return tok.decode(ids[:MAX_USER_TOKENS], skip_special_tokens=True)


def format_chat(tok, text: str, use_pinned_date: bool) -> str:
    msgs = [{"role": "user", "content": text}]
    if getattr(tok, "chat_template", None):
        attempts = (
            [
                {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False, "date_string": PINNED_DATE_STRING},
                {"tokenize": False, "add_generation_prompt": True, "date_string": PINNED_DATE_STRING},
                {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
                {"tokenize": False, "add_generation_prompt": True},
            ]
            if use_pinned_date
            else [
                {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
                {"tokenize": False, "add_generation_prompt": True},
            ]
        )
        for kw in attempts:
            try:
                return tok.apply_chat_template(msgs, **kw)
            except TypeError:
                continue
    return text


def extract_model(gpu_id: int, mk: str, repo_id: str, use_vlm: bool, attn_impl: str, bs: int,
                  all_texts: list[str], slices: dict) -> None:
    out_path = WORK_DIR / f"d06_{mk}_fp16.npz"
    if out_path.exists():
        print(f"[gpu{gpu_id}] SKIP existing {mk}", flush=True)
        return
    t0 = time.time()
    device = f"cuda:{gpu_id}"
    vram_gb = torch.cuda.get_device_properties(gpu_id).total_memory / (1024 ** 3)
    if vram_gb >= 70.0:
        bs = min(192, int(bs * 2.5))
    print(f"\n[gpu{gpu_id}] === Loading {mk} ({repo_id}, attn={attn_impl}, bs={bs}, vram={vram_gb:.0f}GB) ===", flush=True)

    tok = load_tok(repo_id)
    use_pinned = mk in ("llama31_8b", "olmo3_7b")
    add_spec_false = mk in ("llama31_8b", "olmo3_7b")
    fmt_texts = [format_chat(tok, cap_user_tokens(tok, t), use_pinned) for t in all_texts]

    cls = AutoModelForImageTextToText if use_vlm else AutoModelForCausalLM
    model = cls.from_pretrained(repo_id, dtype=torch.bfloat16, device_map={"": gpu_id}, attn_implementation=attn_impl, token=HF_TOKEN)
    model.eval()

    dec_layers, dec_path = get_text_decoder_layers(model)
    n_layers, d_model = len(dec_layers), get_hidden_size(model)
    li_06 = int(round(DEPTH_FRAC * (n_layers - 1)))
    print(f"[gpu{gpu_id}] {mk} loaded in {time.time()-t0:.1f}s: path={dec_path}, L={n_layers}, d={d_model}, li_06={li_06}", flush=True)

    use_ltk = True
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        tkw0 = {"return_tensors": "pt", "padding": True, "truncation": True, "max_length": MAX_SEQ_LENGTH}
        if add_spec_false:
            tkw0["add_special_tokens"] = False
        enc0 = tok(fmt_texts[:2], **tkw0).to(device)
        cap0 = {}
        def _hk0(_m, _i, out):
            h = out[0] if isinstance(out, tuple) else out
            cap0["v"] = h[:, -1, :].detach().float().cpu()
        hd0 = dec_layers[li_06].register_forward_hook(_hk0)
        try:
            _ = model(**enc0, use_cache=False, logits_to_keep=1)
            a = cap0["v"].clone()
            _ = model(**enc0, use_cache=False)
            b = cap0["v"].clone()
            if float((a - b).abs().max()) > 1e-2:
                use_ltk = False
        except TypeError:
            use_ltk = False
        finally:
            hd0.remove()

    # Length-sorted single-pass depth-0.6 extraction
    N = len(fmt_texts)
    H = torch.empty((N, d_model), dtype=torch.float16)
    order = sorted(range(N), key=lambda i: len(fmt_texts[i]))
    cap = {}
    def _hk(_m, _i, out):
        h = out[0] if isinstance(out, tuple) else out
        cap["v"] = h[:, -1, :].detach().to(torch.float16).cpu()
    hd = dec_layers[li_06].register_forward_hook(_hk)
    t1 = time.time()
    try:
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, N, bs):
                b_idx = order[s : s + bs]
                tkw = {"return_tensors": "pt", "padding": True, "truncation": True, "max_length": MAX_SEQ_LENGTH}
                if add_spec_false:
                    tkw["add_special_tokens"] = False
                enc = tok([fmt_texts[i] for i in b_idx], **tkw).to(device)
                if use_ltk:
                    _ = model(**enc, use_cache=False, logits_to_keep=1)
                else:
                    _ = model(**enc, use_cache=False)
                H[torch.tensor(b_idx, dtype=torch.long)] = cap["v"]
    finally:
        hd.remove()

    np.savez(out_path, H=H.numpy(), slices=json.dumps(slices), n_layers=n_layers, d_model=d_model, li_06=li_06)
    print(f"[gpu{gpu_id}] {mk} saved {H.shape} in {time.time()-t1:.1f}s (total {time.time()-t0:.1f}s)", flush=True)
    del model, tok, H
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=str, required=True, choices=["0", "1", "all"])
    args = ap.parse_args()

    sp = json.load(gzip.open(WORK_DIR / "splits_v9b.json.gz", "rt", encoding="utf-8"))
    all_texts, slices, c = [], {}, 0
    for k, lst in sp["blocks"].items():
        slices[k] = [c, c + len(lst)]
        all_texts.extend(lst)
        c += len(lst)

    t0 = time.time()
    if args.gpu == "all":
        for g_id in (0, 1):
            for spec in SHARDS[g_id]:
                extract_model(0, *spec, all_texts, slices)
    else:
        g_id = int(args.gpu)
        for spec in SHARDS[g_id]:
            extract_model(g_id, *spec, all_texts, slices)
    print(f"[gpu{args.gpu}] SHARD COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
