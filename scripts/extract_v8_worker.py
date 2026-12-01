#!/usr/bin/env python3
"""
v8 Stage 1 (2-GPU Sharded Worker) — Single-Pass Extraction for Exp 2 & Exp 3:
  --gpu 0: gemma4_12b, qwen3_4b, olmo3_7b
  --gpu 1: qwen35_9b, llama31_8b, gemma4_e4b

For each model (loaded ONCE in bf16):
  - Pass 1 (3,974 prompts): lightweight per-layer forward hooks slicing ONLY the last prompt token
    into a pre-allocated [B, L, d] fp16 GPU buffer (~18 MB VRAM, zero OOM!) -> all_layers_{mk}_fp16.npz
  - Pass 2 (8,800 prompts: 3,800 extra SQuAD + 5,000 Mixed-Domain): single depth-0.6 hook ->
    exp3_d06_{mk}_fp16.npz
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

WORK_DIR = Path(os.environ.get("WORK_DIR", "./work_v8"))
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


def flatten_blocks(block_dict: dict) -> tuple[list[str], dict]:
    all_t, sl = [], {}
    c = 0
    for k, lst in block_dict.items():
        sl[k] = [c, c + len(lst)]
        all_t.extend(lst)
        c += len(lst)
    return all_t, sl


def extract_model(gpu_id: int, mk: str, repo_id: str, use_vlm: bool, attn_impl: str, bs: int,
                  p1_texts: list[str], p1_slices: dict, p2_texts: list[str], p2_slices: dict) -> None:
    p1_path = WORK_DIR / f"all_layers_{mk}_fp16.npz"
    p2_path = WORK_DIR / f"exp3_d06_{mk}_fp16.npz"
    if p1_path.exists() and p2_path.exists():
        print(f"[gpu{gpu_id}] SKIP existing {mk}", flush=True)
        return

    t0 = time.time()
    device = f"cuda:{gpu_id}"
    print(f"\n[gpu{gpu_id}] === Loading {mk} ({repo_id}, attn={attn_impl}, bs={bs}) ===", flush=True)

    tok = load_tok(repo_id)
    use_pinned = mk in ("llama31_8b", "olmo3_7b")
    add_spec_false = mk in ("llama31_8b", "olmo3_7b")

    fmt1 = [format_chat(tok, cap_user_tokens(tok, t), use_pinned) for t in p1_texts]
    fmt2 = [format_chat(tok, cap_user_tokens(tok, t), use_pinned) for t in p2_texts]

    cls = AutoModelForImageTextToText if use_vlm else AutoModelForCausalLM
    model = cls.from_pretrained(repo_id, dtype=torch.bfloat16, device_map={"": gpu_id}, attn_implementation=attn_impl, token=HF_TOKEN)
    model.eval()

    dec_layers, dec_path = get_text_decoder_layers(model)
    n_layers, d_model = len(dec_layers), get_hidden_size(model)
    li_06 = int(round(DEPTH_FRAC * (n_layers - 1)))
    print(f"[gpu{gpu_id}] {mk} loaded in {time.time()-t0:.1f}s: path={dec_path}, L={n_layers}, d={d_model}, li_06={li_06}", flush=True)

    # Detect whether model.forward supports logits_to_keep=1 AND verify hidden-state parity on last token
    use_ltk = True
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        tkw0 = {"return_tensors": "pt", "padding": True, "truncation": True, "max_length": MAX_SEQ_LENGTH}
        if add_spec_false:
            tkw0["add_special_tokens"] = False
        enc0 = tok(fmt1[:2], **tkw0).to(device)
        cap0 = {}
        def _hk_chk(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            cap0["h"] = h[:, -1, :].float().clone()
        hk_c = dec_layers[li_06].register_forward_hook(_hk_chk)
        try:
            _ = model(**enc0, use_cache=False, logits_to_keep=1)
            h_ltk = cap0["h"]
            _ = model(**enc0, use_cache=False)
            h_full = cap0["h"]
            max_diff = float((h_ltk - h_full).abs().max().item())
            print(f"[gpu{gpu_id}] {mk} logits_to_keep=1 parity max_abs_diff={max_diff:.6f}", flush=True)
            if max_diff > 0.05:
                use_ltk = False
        except TypeError:
            use_ltk = False
        finally:
            hk_c.remove()
        del enc0
        torch.cuda.empty_cache()
    print(f"[gpu{gpu_id}] {mk} logits_to_keep=1 enabled={use_ltk}", flush=True)

    # ==================== PASS 1: ALL-LAYER HOOKS (3,974 prompts) ====================
    t1 = time.time()
    n1 = len(fmt1)
    order1 = sorted(range(n1), key=lambda idx: len(fmt1[idx]))
    H_all = torch.empty((n1, n_layers, d_model), dtype=torch.float16)

    hook_state = {"buf": None, "bi": None, "last_pos": None}

    def _make_layer_hook(li: int):
        def _hk(_m, _i, o):
            h = o[0] if isinstance(o, tuple) else o
            if h.shape[1] == 1:
                hook_state["buf"][:, li, :] = h[:, 0, :].to(torch.float16)
            else:
                hook_state["buf"][:, li, :] = h[hook_state["bi"], hook_state["last_pos"], :].to(torch.float16)
        return _hk

    hooks = [dec_layers[li].register_forward_hook(_make_layer_hook(li)) for li in range(n_layers)]

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, n1, bs):
            b_idxs = order1[s : s + bs]
            B = len(b_idxs)
            tkw = {"return_tensors": "pt", "padding": True, "truncation": True, "max_length": MAX_SEQ_LENGTH}
            if add_spec_false:
                tkw["add_special_tokens"] = False
            enc = tok([fmt1[j] for j in b_idxs], **tkw).to(device)
            seq_l = enc["input_ids"].shape[1]
            am = enc["attention_mask"]
            hook_state["buf"] = torch.empty((B, n_layers, d_model), dtype=torch.float16, device=device)
            hook_state["bi"] = torch.arange(B, device=device)
            hook_state["last_pos"] = (
                torch.full((B,), seq_l - 1, device=device, dtype=torch.long)
                if tok.padding_side == "left"
                else (am.sum(dim=1) - 1)
            )
            if use_ltk:
                _ = model(**enc, use_cache=False, logits_to_keep=1)
            else:
                _ = model(**enc, use_cache=False)
            H_all[torch.tensor(b_idxs, dtype=torch.long)] = hook_state["buf"].cpu()

    for hk in hooks:
        hk.remove()
    hook_state.clear()
    assert torch.isfinite(H_all.float()).all(), f"Non-finite values in Pass 1 for {mk}"
    p1_sec = round(time.time() - t1, 2)
    meta1 = {
        "model_key": mk, "repo_id": repo_id, "num_layers": n_layers, "hidden_size": d_model,
        "layer_index_06": li_06, "depth_frac": DEPTH_FRAC, "slices": p1_slices, "extract_seconds": p1_sec,
    }
    np.savez(p1_path, H_all=H_all.numpy(), meta_json=np.array(json.dumps(meta1)))
    print(f"[gpu{gpu_id}] {mk} Pass 1 saved: {H_all.shape} ({p1_path.stat().st_size/1e9:.2f} GB) in {p1_sec}s", flush=True)
    del H_all
    gc.collect()

    # ==================== PASS 2: DEPTH-0.6 ONLY (8,800 prompts) ====================
    t2 = time.time()
    n2 = len(fmt2)
    order2 = sorted(range(n2), key=lambda idx: len(fmt2[idx]))
    H_p2 = torch.empty((n2, d_model), dtype=torch.float16)
    cap = {}

    def _hk06(_m, _i, o):
        cap["h"] = o[0] if isinstance(o, tuple) else o

    hk06 = dec_layers[li_06].register_forward_hook(_hk06)
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, n2, bs):
            cap.clear()
            b_idxs = order2[s : s + bs]
            B = len(b_idxs)
            tkw = {"return_tensors": "pt", "padding": True, "truncation": True, "max_length": MAX_SEQ_LENGTH}
            if add_spec_false:
                tkw["add_special_tokens"] = False
            enc = tok([fmt2[j] for j in b_idxs], **tkw).to(device)
            seq_l = enc["input_ids"].shape[1]
            am = enc["attention_mask"]
            bi = torch.arange(B, device=device)
            last_pos = (
                torch.full((B,), seq_l - 1, device=device, dtype=torch.long)
                if tok.padding_side == "left"
                else (am.sum(dim=1) - 1)
            )
            if use_ltk:
                _ = model(**enc, use_cache=False, logits_to_keep=1)
            else:
                _ = model(**enc, use_cache=False)
            h06 = cap["h"]
            if h06.shape[1] == 1:
                H_p2[torch.tensor(b_idxs, dtype=torch.long)] = h06[:, 0, :].to(torch.float16).cpu()
            else:
                H_p2[torch.tensor(b_idxs, dtype=torch.long)] = h06[bi, last_pos, :].to(torch.float16).cpu()

    hk06.remove()
    assert torch.isfinite(H_p2.float()).all(), f"Non-finite values in Pass 2 for {mk}"
    p2_sec = round(time.time() - t2, 2)
    meta2 = {
        "model_key": mk, "repo_id": repo_id, "num_layers": n_layers, "hidden_size": d_model,
        "layer_index_06": li_06, "depth_frac": DEPTH_FRAC, "slices": p2_slices, "extract_seconds": p2_sec,
    }
    np.savez(p2_path, H=H_p2.numpy(), meta_json=np.array(json.dumps(meta2)))
    print(f"[gpu{gpu_id}] {mk} Pass 2 saved: {H_p2.shape} ({p2_path.stat().st_size/1e6:.1f} MB) in {p2_sec}s (total {time.time()-t0:.1f}s)", flush=True)

    del H_p2, model, tok
    gc.collect()
    torch.cuda.empty_cache()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", type=int, required=True, choices=[0, 1])
    args = ap.parse_args()

    sp = json.load(gzip.open(WORK_DIR / "splits_v8.json.gz", "rt", encoding="utf-8"))
    p1_texts, p1_slices = flatten_blocks(sp["pass1_blocks"])
    p2_texts, p2_slices = flatten_blocks(sp["pass2_blocks"])
    print(f"[gpu{args.gpu}] Starting shard: P1={len(p1_texts)} prompts (all-layer), P2={len(p2_texts)} prompts (d=0.6)", flush=True)

    t0 = time.time()
    for mk, repo_id, use_vlm, attn_impl, bs in SHARDS[args.gpu]:
        extract_model(args.gpu, mk, repo_id, use_vlm, attn_impl, bs, p1_texts, p1_slices, p2_texts, p2_slices)
    print(f"[gpu{args.gpu}] SHARD COMPLETE in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
