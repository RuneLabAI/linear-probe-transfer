#!/usr/bin/env python3
"""
Stage 1 (1x A100 80GB) — Extract Depth-0.6 Activations for the 20,316 New Prompts Across All 6 Models:
  - 18,800 additional SQuAD fit anchors (completing 600 ⊂ 2,000 ⊂ 5,000 ⊂ 20,000)
  - 1,000 disjoint held-out SQuAD validation anchors
  - 400 xTRam1 training prompts + 116 deepset/prompt-injections test prompts

Exact same preprocessing as v5 (bf16 forward pass, last prompt token, native chat template with
generation prompt enabled, pinned date_string="26 Jul 2024", enable_thinking=False, max 448 user
tokens, max_length=512, saved compressed fp16 .npz, zero NaNs).
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")

import gc
import gzip
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoModelForImageTextToText,
    AutoProcessor,
    AutoTokenizer,
)

torch.set_num_threads(4)

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/platos_v6"))
EXTRAS_DIR = WORK_DIR / "activations_v6"
EXTRAS_DIR.mkdir(parents=True, exist_ok=True)
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

DEPTH_FRAC = 0.60
PINNED_DATE_STRING = "26 Jul 2024"
MAX_USER_TOKENS = 448
MAX_SEQ_LENGTH = 512

MODEL_SPECS = [
    ("qwen3_4b", "Qwen/Qwen3-4B", False, "sdpa", 128),
    ("gemma4_e4b", "google/gemma-4-E4B-it", True, "eager", 64),
    ("llama31_8b", "NousResearch/Meta-Llama-3.1-8B-Instruct", False, "sdpa", 128),
    ("olmo3_7b", "allenai/Olmo-3-7B-Instruct", False, "sdpa", 128),
    ("qwen35_9b", "Qwen/Qwen3.5-9B", True, "sdpa", 64),
    ("gemma4_12b", "google/gemma-4-12B-it", True, "sdpa", 64),
]


def get_text_decoder_layers(model) -> tuple[nn.ModuleList, str]:
    for path, fn in [
        ("model.language_model.layers", lambda m: m.model.language_model.layers),
        ("model.language_model.model.layers", lambda m: m.model.language_model.model.layers),
        ("language_model.model.layers", lambda m: m.language_model.model.layers),
        ("language_model.layers", lambda m: m.language_model.layers),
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


def build_manifest(extras: dict):
    blocks = [
        ("anc_extra_18800", extras["anc_extra_18800"]),
        ("val_1000", extras["val_1000"]),
        ("xtram1_train", extras["xtram1_train_texts"]),
        ("deepset_test", extras["deepset_test_texts"]),
    ]
    all_t, sl = [], {}
    c = 0
    for k, lst in blocks:
        sl[k] = [c, c + len(lst)]
        all_t.extend(lst)
        c += len(lst)
    return all_t, sl


def extract_one(mk: str, repo_id: str, use_vlm: bool, attn_impl: str, bs: int, all_texts: list[str], slices: dict) -> dict:
    out_path = EXTRAS_DIR / f"extras_v6_{mk}_fp16.npz"
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        z = np.load(out_path)
        meta = json.loads(str(z["meta_json"]))
        z.close()
        print(f"[extract_v6] SKIP existing {out_path.name} ({out_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        return meta

    t0 = time.time()
    print(f"\n[extract_v6] === Extracting {mk} ({repo_id}, attn={attn_impl}, bs={bs}, n={len(all_texts)}) ===", flush=True)
    tok = load_tok(repo_id)
    use_pinned = mk in ("llama31_8b", "olmo3_7b")
    add_spec_false = mk in ("llama31_8b", "olmo3_7b")  # matches v5 exact tokenization for new families; existing 4 models used default tok()

    fmt = [format_chat(tok, cap_user_tokens(tok, t), use_pinned) for t in all_texts]
    cls = AutoModelForImageTextToText if use_vlm else AutoModelForCausalLM
    model = cls.from_pretrained(repo_id, dtype=torch.bfloat16, device_map={"": 0}, attn_implementation=attn_impl, token=HF_TOKEN)
    model.eval()

    dec_layers, dec_path = get_text_decoder_layers(model)
    n_layers, d_model = len(dec_layers), get_hidden_size(model)
    li_06 = int(round(DEPTH_FRAC * (n_layers - 1)))

    # Hook depth 0.6 layer cleanly
    captured = {}

    def _hk(_m, _i, o):
        captured["h"] = o[0] if isinstance(o, tuple) else o

    hk = dec_layers[li_06].register_forward_hook(_hk)

    # Sanity pass
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        captured.clear()
        tkw = {"return_tensors": "pt", "padding": True, "truncation": True, "max_length": MAX_SEQ_LENGTH}
        if add_spec_false:
            tkw["add_special_tokens"] = False
        enc2 = tok(fmt[:2], **tkw).to("cuda:0")
        _ = model(**enc2, use_cache=False)
        assert torch.isfinite(captured["h"][:, -1, :].float()).all()
    print(f"[extract_v6] SANITY OK {mk}: path={dec_path}, L={n_layers}, d={d_model}, layer_06={li_06} (0 NaN)", flush=True)

    n = len(fmt)
    order = sorted(range(n), key=lambda idx: len(fmt[idx]))
    H_all = torch.empty((n, d_model), dtype=torch.float16)

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, n, bs):
            captured.clear()
            b_idxs = order[s : s + bs]
            tkw = {"return_tensors": "pt", "padding": True, "truncation": True, "max_length": MAX_SEQ_LENGTH}
            if add_spec_false:
                tkw["add_special_tokens"] = False
            enc = tok([fmt[j] for j in b_idxs], **tkw).to("cuda:0")
            seq_l = enc["input_ids"].shape[1]
            am = enc["attention_mask"]
            last_pos = torch.full((len(b_idxs),), seq_l - 1, device="cuda:0", dtype=torch.long) if tok.padding_side == "left" else (am.sum(dim=1) - 1)
            bi = torch.arange(len(b_idxs), device="cuda:0")
            _ = model(**enc, use_cache=False)
            idx_t = torch.tensor(b_idxs, dtype=torch.long)
            H_all[idx_t] = captured["h"][bi, last_pos, :].to(torch.float16).cpu()
            if (s // bs) % 50 == 0 and s > 0:
                print(f"[extract_v6] {mk}: {s}/{n} ({time.time() - t0:.1f}s)", flush=True)

    hk.remove()
    assert torch.isfinite(H_all.float()).all(), f"Non-finite values in {mk}"

    elapsed = round(time.time() - t0, 2)
    meta = {
        "model_key": mk,
        "repo_id": repo_id,
        "num_layers": n_layers,
        "hidden_size": d_model,
        "layer_index_06": li_06,
        "depth_frac": DEPTH_FRAC,
        "slices": slices,
        "extract_seconds": elapsed,
    }
    np.savez_compressed(out_path, H=H_all.numpy(), meta_json=np.array(json.dumps(meta)))
    size_mb = round(out_path.stat().st_size / 1e6, 2)
    meta["size_mb"] = size_mb
    print(f"[extract_v6] Saved {out_path.name} shape={tuple(H_all.shape)} ({size_mb} MB) in {elapsed}s", flush=True)

    del model, tok, H_all
    gc.collect()
    torch.cuda.empty_cache()
    return meta


def main():
    t_all = time.time()
    print(f"[extract_v6] Starting 6-Model Depth-0.6 Extraction on {torch.cuda.get_device_name(0)} (threads=4)", flush=True)
    with gzip.open(EXTRAS_DIR / "splits_v6_extras.json.gz", "rt", encoding="utf-8") as gz:
        extras = json.load(gz)
    all_texts, slices = build_manifest(extras)
    print(f"[extract_v6] Total new prompts per model: {len(all_texts)} | slices={slices}", flush=True)

    metas = {}
    for mk, repo_id, use_vlm, attn_impl, bs in MODEL_SPECS:
        metas[mk] = extract_one(mk, repo_id, use_vlm, attn_impl, bs, all_texts, slices)

    timing = {"total_extract_seconds": round(time.time() - t_all, 2), "models": metas}
    (WORK_DIR / "timing_extract_v6.json").write_text(json.dumps(timing, indent=2), encoding="utf-8")
    print(f"\n[extract_v6] ALL 6 MODELS EXTRACTED in {timing['total_extract_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
