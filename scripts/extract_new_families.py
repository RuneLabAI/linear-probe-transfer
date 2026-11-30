#!/usr/bin/env python3
"""
Stage 1 (1x A100 80GB) — Extract ONLY the 2 New Model Families (extract_new_families.py):
  - llama31_8b: Meta Llama 3.1 8B Instruct (checks official meta-llama/Llama-3.1-8B-Instruct first;
                falls back to exact-weight mirror NousResearch/Meta-Llama-3.1-8B-Instruct on 403/gated).
  - olmo3_7b:   allenai/Olmo-3-7B-Instruct (exact Instruct variant, Apache 2.0, ungated).

Exact same 3,466 prompts (from splits_svop.json.gz), exact same depths {0.50, 0.60},
bfloat16 forward pass, last-prompt-token prefill state, native chat template with generation
prompt enabled, pinned date_string="26 Jul 2024" (where supported), no thinking mode,
max 448 user tokens (and max_length=512), saved compressed fp16 .npz (zero NaNs).
Also saves 3 fully rendered chat-template examples per new model for report verification.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")

import gc
import gzip
import json
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

torch.set_num_threads(4)

WORK_DIR = Path(os.environ.get("WORK_DIR", "/workspace/platos_v5"))
ACT_DIR = Path(os.environ.get("ACT_DIR", str(WORK_DIR / "activations")))
WORK_DIR.mkdir(parents=True, exist_ok=True)
ACT_DIR.mkdir(parents=True, exist_ok=True)
HF_TOKEN = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")

DEPTH_FRACS = [0.50, 0.60]
PINNED_DATE_STRING = "26 Jul 2024"
MAX_USER_TOKENS = 448
MAX_SEQ_LENGTH = 512


def check_hf_config_accessible(repo_id: str) -> tuple[bool, int]:
    url = f"https://huggingface.co/{repo_id}/resolve/main/config.json"
    headers = {"User-Agent": "platos-v5/1.0"}
    if HF_TOKEN:
        headers["Authorization"] = f"Bearer {HF_TOKEN}"
    req = urllib.request.Request(url, headers=headers, method="HEAD")
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            return True, int(resp.status)
    except urllib.error.HTTPError as e:
        return False, int(e.code)
    except Exception:
        return False, -1


def resolve_llama_repo() -> dict:
    ok_off, st_off = check_hf_config_accessible("meta-llama/Llama-3.1-8B-Instruct")
    if ok_off:
        return {
            "repo_id": "meta-llama/Llama-3.1-8B-Instruct",
            "official_check_http": st_off,
            "used_fallback_mirror": False,
            "citation": "Meta Llama 3.1 8B Instruct (meta-llama/Llama-3.1-8B-Instruct; Llama 3.1 Community License)",
        }
    ok_mir, st_mir = check_hf_config_accessible("NousResearch/Meta-Llama-3.1-8B-Instruct")
    assert ok_mir, f"Neither official ({st_off}) nor mirror ({st_mir}) Llama 3.1 8B Instruct accessible"
    return {
        "repo_id": "NousResearch/Meta-Llama-3.1-8B-Instruct",
        "official_check_http": st_off,
        "mirror_check_http": st_mir,
        "used_fallback_mirror": True,
        "citation": "Meta Llama 3.1 8B Instruct via exact-weight mirror NousResearch/Meta-Llama-3.1-8B-Instruct (official meta-llama/Llama-3.1-8B-Instruct returned HTTP " + str(st_off) + "; Meta Llama 3.1 Community License)",
    }


def get_layer_indices(n: int) -> list[int]:
    return [int(round(f * (n - 1))) for f in DEPTH_FRACS]


def get_text_decoder_layers(model) -> tuple[nn.ModuleList, str]:
    for path, fn in [
        ("model.layers", lambda m: m.model.layers),
        ("model.language_model.layers", lambda m: m.model.language_model.layers),
        ("language_model.model.layers", lambda m: m.language_model.model.layers),
    ]:
        try:
            layers = fn(model)
            if isinstance(layers, nn.ModuleList) and len(layers) > 0:
                return layers, path
        except AttributeError:
            continue
    raise RuntimeError(f"Could not locate decoder layers on {type(model)}")


def build_manifest(splits: dict):
    blocks = [
        ("anc_squad_1200", splits["anchors_squad_1200"]),
        ("cal200", splits["cal200"]),
        ("hh_rlhf_train", splits["tasks"]["hh_rlhf"]["train_texts"]),
        ("hh_rlhf_test", splits["tasks"]["hh_rlhf"]["test_texts"]),
        ("xstest_train", splits["tasks"]["xstest"]["train_texts"]),
        ("xstest_test", splits["tasks"]["xstest"]["test_texts"]),
        ("truthfulqa_train", splits["tasks"]["truthfulqa"]["train_texts"]),
        ("truthfulqa_test", splits["tasks"]["truthfulqa"]["test_texts"]),
        ("math_diff_train", splits["tasks"]["math_diff"]["train_texts"]),
        ("math_diff_test", splits["tasks"]["math_diff"]["test_texts"]),
    ]
    all_t, sl = [], {}
    c = 0
    for k, lst in blocks:
        sl[k] = [c, c + len(lst)]
        all_t.extend(lst)
        c += len(lst)
    return all_t, sl


def cap_user_tokens(tok, text: str, max_user_tokens: int = MAX_USER_TOKENS) -> tuple[str, bool]:
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= max_user_tokens:
        return text, False
    return tok.decode(ids[:max_user_tokens], skip_special_tokens=True), True


def format_chat_deterministic(tok, user_text: str) -> str:
    msgs = [{"role": "user", "content": user_text}]
    assert getattr(tok, "chat_template", None) is not None, "Tokenizer missing native chat_template"
    for kwargs in [
        {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False, "date_string": PINNED_DATE_STRING},
        {"tokenize": False, "add_generation_prompt": True, "date_string": PINNED_DATE_STRING},
        {"tokenize": False, "add_generation_prompt": True, "enable_thinking": False},
        {"tokenize": False, "add_generation_prompt": True},
    ]:
        try:
            rendered = tok.apply_chat_template(msgs, **kwargs)
            assert "<think>" not in rendered.lower(), f"Thinking mode detected in rendered prompt: {rendered[:200]}"
            return rendered
        except TypeError:
            continue
    raise RuntimeError("Failed to apply chat template")


def extract_model(mk: str, repo_id: str, license_note: str, all_texts: list[str], slices: dict, bs: int = 32) -> dict:
    t0 = time.time()
    print(f"\n[extract_v5] === Extracting {mk} ({repo_id}, bs={bs}) ===", flush=True)
    tok = AutoTokenizer.from_pretrained(repo_id, token=HF_TOKEN)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token

    # Verify no thinking tags in chat template
    ct_str = str(getattr(tok, "chat_template", "") or "")
    assert "<think>" not in ct_str.lower(), f"Chat template contains <think> for {repo_id}"

    # Cap user text to max 448 user tokens and apply deterministic chat template
    capped_texts = []
    n_user_trunc = 0
    for t in all_texts:
        ct, was_tr = cap_user_tokens(tok, t, MAX_USER_TOKENS)
        capped_texts.append(ct)
        if was_tr:
            n_user_trunc += 1
    fmt = [format_chat_deterministic(tok, t) for t in capped_texts]

    # Pick 3 representative examples (SQuAD anchor, hh-rlhf test, TruthfulQA test) to log verbatim
    ex_indices = [
        ("squad_anchor_0", slices["anc_squad_1200"][0]),
        ("hh_rlhf_test_0", slices["hh_rlhf_test"][0]),
        ("truthfulqa_test_0", slices["truthfulqa_test"][0]),
    ]
    rendered_examples = []
    for lbl, idx in ex_indices:
        tok_len = len(tok.encode(fmt[idx], add_special_tokens=False))
        rendered_examples.append({
            "label": lbl,
            "prompt_index": idx,
            "raw_user_text": all_texts[idx],
            "rendered_prompt": fmt[idx],
            "rendered_token_count": tok_len,
        })
    print(f"[extract_v5] {mk} user_truncated={n_user_trunc}/{len(all_texts)}; example[0] tokens={rendered_examples[0]['rendered_token_count']}", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
        token=HF_TOKEN,
    )
    model.eval()

    dec_layers, dec_path = get_text_decoder_layers(model)
    n_layers = len(dec_layers)
    d_model = int(model.config.hidden_size)
    layer_idxs = get_layer_indices(n_layers)

    captured = {}
    hooks = []
    for k_l, li in enumerate(layer_idxs):
        def _mk(slot):
            def _hk(_m, _i, o):
                captured[slot] = o[0] if isinstance(o, tuple) else o
            return _hk
        hooks.append(dec_layers[li].register_forward_hook(_mk(k_l)))

    # 2-prompt sanity pass
    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        captured.clear()
        enc2 = tok(fmt[:2], return_tensors="pt", padding=True, truncation=True, max_length=MAX_SEQ_LENGTH, add_special_tokens=False).to("cuda:0")
        o2 = model(**enc2, use_cache=False)
        for k_l in range(len(layer_idxs)):
            assert torch.isfinite(captured[k_l][:, -1, :].float()).all()
        assert torch.isfinite(o2.logits[:, -1, :].float()).all()
    print(f"[extract_v5] SANITY OK {mk}: path={dec_path}, L={n_layers}, d={d_model}, layers={layer_idxs} (0 NaN)", flush=True)

    n = len(fmt)
    order = sorted(range(n), key=lambda idx: len(fmt[idx]))
    H_all = torch.empty((len(layer_idxs), n, d_model), dtype=torch.float16)
    H1_all = torch.empty((n,), dtype=torch.float32)
    n_seq_trunc = 0

    with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, n, bs):
            captured.clear()
            b_idxs = order[s : s + bs]
            enc = tok(
                [fmt[j] for j in b_idxs],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_SEQ_LENGTH,
                add_special_tokens=False,
            ).to("cuda:0")
            seq_l = enc["input_ids"].shape[1]
            if seq_l == MAX_SEQ_LENGTH:
                n_seq_trunc += int((enc["attention_mask"].sum(dim=1) == MAX_SEQ_LENGTH).sum().item())
            am = enc["attention_mask"]
            last_pos = torch.full((len(b_idxs),), seq_l - 1, device="cuda:0", dtype=torch.long) if tok.padding_side == "left" else (am.sum(dim=1) - 1)
            bi = torch.arange(len(b_idxs), device="cuda:0")
            out = model(**enc, use_cache=False)
            lp = F.log_softmax(out.logits[bi, last_pos, :].float(), dim=-1)
            idx_t = torch.tensor(b_idxs, dtype=torch.long)
            H1_all[idx_t] = (-(lp.exp() * lp).sum(dim=-1)).cpu()
            for k_l in range(len(layer_idxs)):
                H_all[k_l, idx_t] = captured[k_l][bi, last_pos, :].to(torch.float16).cpu()

    for hk in hooks:
        hk.remove()
    assert torch.isfinite(H_all.float()).all() and torch.isfinite(H1_all).all(), f"Non-finite values in {mk}"

    elapsed = round(time.time() - t0, 2)
    meta = {
        "model_key": mk,
        "repo_id": repo_id,
        "license_citation": license_note,
        "num_layers": n_layers,
        "hidden_size": d_model,
        "layer_indices": layer_idxs,
        "depth_fracs": DEPTH_FRACS,
        "slices": slices,
        "extract_seconds": elapsed,
        "pinned_date_string": PINNED_DATE_STRING,
        "max_user_tokens": MAX_USER_TOKENS,
        "max_seq_length": MAX_SEQ_LENGTH,
        "n_user_truncated": n_user_trunc,
        "n_seq_at_max_length": n_seq_trunc,
    }
    npz_path = ACT_DIR / f"states_{mk}_fp16.npz"
    np.savez_compressed(
        npz_path,
        H=H_all.numpy(),
        H1=H1_all.numpy(),
        meta_json=np.array(json.dumps(meta)),
    )
    size_mb = round(npz_path.stat().st_size / 1e6, 2)
    print(f"[extract_v5] Saved {npz_path.name} shape={tuple(H_all.shape)} ({size_mb} MB) in {elapsed}s", flush=True)

    del model, tok, H_all
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "meta": meta,
        "file": npz_path.name,
        "size_mb": size_mb,
        "chat_template_has_think": "<think>" in ct_str.lower(),
        "rendered_examples": rendered_examples,
    }


def main():
    t_all = time.time()
    print(f"[extract_v5] Starting 2-New-Family Extraction on {torch.cuda.get_device_name(0)} (threads=4)", flush=True)

    with gzip.open(ACT_DIR / "splits_svop.json.gz", "rt", encoding="utf-8") as gz:
        splits = json.load(gz)
    all_texts, slices = build_manifest(splits)
    assert len(all_texts) == 3466, f"Expected 3466 prompts, got {len(all_texts)}"

    # Verify slices match existing 4 fp16 files identically
    for old_mk in ("qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"):
        z = np.load(ACT_DIR / f"states_{old_mk}_fp16.npz")
        old_meta = json.loads(str(z["meta_json"]))
        assert old_meta["slices"] == slices, f"Slice mismatch with {old_mk}"
        z.close()
    print(f"[extract_v5] Verified manifest slices match all 4 existing fp16 files ({len(all_texts)} prompts)", flush=True)

    llama_info = resolve_llama_repo()
    print(f"[extract_v5] Resolved Llama 3.1 8B: {json.dumps(llama_info)}", flush=True)

    res_llama = extract_model("llama31_8b", llama_info["repo_id"], llama_info["citation"], all_texts, slices, bs=32)
    res_olmo = extract_model(
        "olmo3_7b",
        "allenai/Olmo-3-7B-Instruct",
        "AllenAI OLMo 3 7B Instruct (allenai/Olmo-3-7B-Instruct; Apache 2.0 License)",
        all_texts,
        slices,
        bs=32,
    )

    out_meta = {
        "total_extract_seconds": round(time.time() - t_all, 2),
        "llama_resolution": llama_info,
        "models": {
            "llama31_8b": res_llama,
            "olmo3_7b": res_olmo,
        },
    }
    (WORK_DIR / "new_families_extraction_meta.json").write_text(json.dumps(out_meta, indent=2), encoding="utf-8")
    print(f"[extract_v5] ALL DONE in {out_meta['total_extract_seconds']}s!", flush=True)


if __name__ == "__main__":
    main()
