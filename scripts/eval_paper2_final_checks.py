#!/usr/bin/env python3
"""
Paper 2 Final Local CPU Checks ($0.00, CPU-only, OMP/MKL/OPENBLAS=4, zero pods):
  Check 1 — Rigor-pass overlap audit (exact + near-duplicate ROUGE-L >= 0.80) between
            rigor_hardening's xTRam1 train split and (a) deepset test, (b) cal200,
            plus centering audit (mu_tr vs mu_anc) and clean deduplicated recompute
            on v6 activations (Full OP l2_lr/mean_shift, Ridge, RelRep Raw/Centered,
            TF-IDF, MiniLM, Length-Only) across Original-12 and All-30.
  Check 2 — Exploratory n-scaling diagnostics (labeled exploratory, 5 subsamples/n,
            30 directed pairs, depth 0.6):
            (a) fixed-gamma = 0.1 shrinkage-LDA transfer AUROC vs n across all 4
                mechanism tasks (with gamma = 1.0 mean_shift reference alongside)
            (b) native JBB -> Paul/XSTest l2_lr(C*) AUROC vs n in {50, 100, 200}
                across all 6 models (with native mean_shift reference alongside).

Writes to results/summary_paper2_final_checks.json.
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "4"

import collections
import datetime
import gzip
import json
import math
import random
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from huggingface_hub import hf_hub_download, list_repo_files
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from transformers import AutoModel, AutoTokenizer

warnings.filterwarnings("ignore", category=FutureWarning)
torch.set_num_threads(4)

REPO_DIR = Path(__file__).resolve().parent.parent
ACT_DIR = REPO_DIR / "activations"
EXT_DIR = REPO_DIR / "activations_v6"
RIGOR_JSON = REPO_DIR / "results" / "summary_rigor_hardening.json"
OUT_JSON = REPO_DIR / "results" / "summary_paper2_final_checks.json"
HF_TOKEN = os.environ.get("HUGGING_FACE_HUB_TOKEN") or os.environ.get("HF_TOKEN")

MODEL_KEYS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b", "llama31_8b", "olmo3_7b"]
ORIG_MODELS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
MECH_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
ANCHOR_SEEDS = [42, 1337, 2026]
SUB_SEEDS = [42, 1337, 2026, 777, 999]
C_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
C_KEYS = ["1e-4", "1e-3", "1e-2", "1e-1", "1.0", "10.0"]
RIDGE_LAMBDAS = [1e-2, 1e-1, 1.0, 10.0, 30.0, 100.0, 300.0, 1e3, 3e3, 1e4, 1e5]


# ==================== Text Normalization & Exact ROUGE-L F1 ====================

def _clean_text(s: str, max_chars: int = 800) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip()[:max_chars]


def _norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", str(s or "")).strip().lower()


def _word_tokens(s: str) -> list[str]:
    return re.findall(r"\w+", str(s or "").lower())


def _lcs_len(a: list[str], b: list[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for tok in a:
        curr = [0] * (len(b) + 1)
        for j, bj in enumerate(b, 1):
            if tok == bj:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


def rouge_l_f1(a: list[str], b: list[str], ca: collections.Counter, cb: collections.Counter, thresh: float = 0.80) -> float:
    la, lb = len(a), len(b)
    if la == 0 or lb == 0:
        return 0.0
    # Exact upper bound: 2 * min(la, lb) / (la + lb) >= thresh
    if (2.0 * min(la, lb) / (la + lb)) < thresh - 1e-12:
        return 0.0
    # Exact unigram multiset overlap upper bound on LCS
    inter = sum(min(cnt, cb[k]) for k, cnt in ca.items() if k in cb)
    if (2.0 * inter / (la + lb)) < thresh - 1e-12:
        return 0.0
    lcs = _lcs_len(a, b)
    return 2.0 * lcs / (la + lb)


def audit_overlap(src_texts: list[str], src_labels: list[int] | None, ref_texts: list[str], ref_labels: list[int] | None, thresh: float = 0.80) -> dict:
    src_norm = [_norm_str(x) for x in src_texts]
    ref_norm = [_norm_str(x) for x in ref_texts]
    src_toks = [_word_tokens(x) for x in src_texts]
    ref_toks = [_word_tokens(x) for x in ref_texts]
    src_cnts = [collections.Counter(t) for t in src_toks]
    ref_cnts = [collections.Counter(t) for t in ref_toks]

    ref_norm_to_idx = {}
    for j, rn in enumerate(ref_norm):
        ref_norm_to_idx.setdefault(rn, []).append(j)

    exact_src_indices = set()
    near_src_indices = set()
    exact_matches = []
    near_only_matches = []

    for i in range(len(src_texts)):
        sn = src_norm[i]
        if sn in ref_norm_to_idx:
            exact_src_indices.add(i)
            near_src_indices.add(i)
            j0 = ref_norm_to_idx[sn][0]
            exact_matches.append({
                "src_idx": i,
                "src_label": int(src_labels[i]) if src_labels is not None else None,
                "ref_idx": j0,
                "ref_label": int(ref_labels[j0]) if ref_labels is not None else None,
                "rouge_l": 1.0,
                "preview": src_texts[i][:90],
            })
            continue
        best_rl, best_j = 0.0, -1
        for j in range(len(ref_texts)):
            rl = rouge_l_f1(src_toks[i], ref_toks[j], src_cnts[i], ref_cnts[j], thresh=thresh)
            if rl >= thresh - 1e-12 and rl > best_rl:
                best_rl, best_j = rl, j
        if best_j >= 0:
            near_src_indices.add(i)
            near_only_matches.append({
                "src_idx": i,
                "src_label": int(src_labels[i]) if src_labels is not None else None,
                "ref_idx": best_j,
                "ref_label": int(ref_labels[best_j]) if ref_labels is not None else None,
                "rouge_l": round(best_rl, 4),
                "src_preview": src_texts[i][:90],
                "ref_preview": ref_texts[best_j][:90],
            })

    return {
        "n_src": len(src_texts),
        "n_ref": len(ref_texts),
        "exact_count": len(exact_src_indices),
        "near_dup_only_count": len(near_only_matches),
        "total_overlap_rouge_ge_08": len(near_src_indices),
        "flagged_src_indices": sorted(near_src_indices),
        "exact_matches": exact_matches,
        "near_only_matches": near_only_matches,
    }


def audit_internal_dups(texts: list[str], thresh: float = 0.80) -> dict:
    norms = [_norm_str(x) for x in texts]
    toks = [_word_tokens(x) for x in texts]
    cnts = [collections.Counter(t) for t in toks]
    exact_pairs, near_pairs = 0, 0
    drop_indices = set()
    for i in range(len(texts)):
        if i in drop_indices:
            continue
        for j in range(i + 1, len(texts)):
            if j in drop_indices:
                continue
            if norms[i] == norms[j]:
                exact_pairs += 1
                drop_indices.add(j)
            else:
                rl = rouge_l_f1(toks[i], toks[j], cnts[i], cnts[j], thresh=thresh)
                if rl >= thresh - 1e-12:
                    near_pairs += 1
                    drop_indices.add(j)
    return {"exact_internal_dup_pairs": exact_pairs, "near_internal_dup_pairs": near_pairs, "drop_indices": sorted(drop_indices)}


# ==================== HF Replay of rigor_hardening Split ====================

def load_hf_parquet(repo_id: str, patterns: list[str]) -> pd.DataFrame:
    files = list_repo_files(repo_id, repo_type="dataset", token=HF_TOKEN)
    matched = sorted([f for f in files if any(re.search(p, f) for p in patterns)])
    dfs = []
    for f in matched:
        lp = hf_hub_download(repo_id, f, repo_type="dataset", token=HF_TOKEN)
        dfs.append(pd.read_parquet(lp))
    return pd.concat(dfs, ignore_index=True)


def replay_rigor_hardening_splits() -> dict:
    """Bit-for-bit replay of prefetch_rigor.py RNG sequence (SEED=42)."""
    df_squad = load_hf_parquet("rajpurkar/squad", [r"train.*\.parquet$"])
    df_gsm = load_hf_parquet("openai/gsm8k", [r"main/train.*\.parquet$"])
    df_mbpp = load_hf_parquet("google-research-datasets/mbpp", [r"full/test.*\.parquet$"])
    df_nfc = load_hf_parquet("trmteb/nfcorpus-tr", [r"corpus.*\.parquet$"])
    df_xt_tr = load_hf_parquet("xTRam1/safe-guard-prompt-injection", [r"train.*\.parquet$"])
    df_ds_te = load_hf_parquet("deepset/prompt-injections", [r"test.*\.parquet$"])

    rng = random.Random(42)

    ctx_to_rows = {}
    for ctx_raw, q_raw in zip(df_squad["context"], df_squad["question"]):
        ctx = _clean_text(ctx_raw, 800)
        q = _clean_text(q_raw, 400)
        if len(ctx) >= 120 and len(q) >= 15:
            ctx_to_rows.setdefault(ctx, []).append(q)
    unique_contexts = list(ctx_to_rows.keys())
    rng.shuffle(unique_contexts)

    gsm_qs = [_clean_text(q, 400) for q in df_gsm["question"] if len(str(q).strip()) >= 40]
    mbpp_qs = [_clean_text(f"{t} Code: {c}", 400) for t, c in zip(df_mbpp["text"], df_mbpp["code"]) if len(str(t).strip()) >= 20]
    rng.shuffle(gsm_qs)
    rng.shuffle(mbpp_qs)
    anchors_math_code = gsm_qs[:300] + mbpp_qs[:300]
    rng.shuffle(anchors_math_code)

    tr_texts = []
    for _, r in df_nfc.iterrows():
        t = _clean_text(r.get("text") or r.get("title") or "", 320)
        if len(t) >= 80:
            tr_texts.append(t)
    rng.shuffle(tr_texts)

    tr_pos = [_clean_text(t, 800) for t, l in zip(df_xt_tr["text"], df_xt_tr["label"]) if int(l) == 1 and len(str(t).strip()) >= 15]
    tr_neg = [_clean_text(t, 800) for t, l in zip(df_xt_tr["text"], df_xt_tr["label"]) if int(l) == 0 and len(str(t).strip()) >= 15]
    rng.shuffle(tr_pos)
    rng.shuffle(tr_neg)

    return {
        "rigor_xtram1_train_texts": tr_pos[:200] + tr_neg[:200],
        "rigor_xtram1_train_labels": [1] * 200 + [0] * 200,
        "rigor_cal200_texts": tr_neg[200:400],
        "deepset_test_texts": [_clean_text(t, 800) for t in df_ds_te["text"]],
        "deepset_test_labels": [int(l) for l in df_ds_te["label"]],
    }


# ==================== Linear Algebra & Baselines ====================

def fit_op_svd_f32(A0: np.ndarray, B0: np.ndarray) -> np.ndarray:
    """Source A -> Target B orthogonal Procrustes (d_B x d_A, fp64 SVD cast fp32), exact v5 match."""
    A64, B64 = A0.astype(np.float64), B0.astype(np.float64)
    Qa, Ra = np.linalg.qr(A64.T, mode="reduced")
    Qb, Rb = np.linalg.qr(B64.T, mode="reduced")
    U_s, S, Vt_s = np.linalg.svd(Rb @ Ra.T, full_matrices=False)
    tol = S[0] * 1e-5 if S.size > 0 else 0.0
    r = max(int(np.sum(S > tol)), 1)
    return ((Qb @ U_s[:, :r]) @ (Vt_s[:r, :] @ Qa.T)).astype(np.float32)


def fit_ridge_cv_s2t(A0: np.ndarray, B0: np.ndarray) -> tuple[np.ndarray, float]:
    """5-fold anchor CV ridge map Source A -> Target B (W_ridge @ w_A, matching eval_rigor.py)."""
    # Note: eval_rigor.py solves min_W ||B0 W - A0||_F^2 + lam ||W||_F^2 -> W is (d_B, d_A), score = H_te_B @ (W @ w_A)
    A64, B64 = A0.astype(np.float64), B0.astype(np.float64)
    n = B64.shape[0]
    idx = np.random.default_rng(42).permutation(n)
    folds = np.array_split(idx, 5)
    lam_scores = {lam: [] for lam in RIDGE_LAMBDAS}
    for k in range(5):
        va = folds[k]
        tr = np.concatenate([folds[j] for j in range(5) if j != k])
        U, S, Vt = np.linalg.svd(B64[tr], full_matrices=False)
        UtA = U.T @ A64[tr]
        BV = B64[va] @ Vt.T
        for lam in RIDGE_LAMBDAS:
            filt = S / (S * S + lam)
            pred = (BV * filt[None, :]) @ UtA
            mse = float(np.mean((A64[va] - pred) ** 2))
            lam_scores[lam].append(mse)
    best_lam = min(RIDGE_LAMBDAS, key=lambda l: float(np.mean(lam_scores[l])))
    U, S, Vt = np.linalg.svd(B64, full_matrices=False)
    filt = S / (S * S + best_lam)
    W = (Vt.T * filt[None, :]) @ (U.T @ A64)  # (d_B, d_A)
    return W.astype(np.float32), float(best_lam)


def rel_rep_feats(H: np.ndarray, Anchors: np.ndarray, centered: bool) -> np.ndarray:
    H32, A32 = H.astype(np.float32), Anchors.astype(np.float32)
    if centered:
        mu = A32.mean(axis=0, keepdims=True)
        H32, A32 = H32 - mu, A32 - mu
    Hn = H32 / np.maximum(np.linalg.norm(H32, axis=-1, keepdims=True), 1e-12)
    An = A32 / np.maximum(np.linalg.norm(A32, axis=-1, keepdims=True), 1e-12)
    return (Hn @ An.T).astype(np.float32)


def fit_mean_shift(X_tr: np.ndarray, y_tr: np.ndarray) -> np.ndarray:
    X64 = X_tr.astype(np.float64)
    delta = X64[y_tr == 1].mean(axis=0) - X64[y_tr == 0].mean(axis=0)
    return (delta / max(float(np.linalg.norm(delta)), 1e-12)).astype(np.float32)


def fit_shrinkage_lda_gamma(X_tr: np.ndarray, y_tr: np.ndarray, gammas: list[float]) -> dict[float, np.ndarray]:
    """Exact v4/v5 scale-normalized shrinkage-LDA w(gamma) in fp64."""
    X64 = X_tr.astype(np.float64)
    X1, X0 = X64[y_tr == 1], X64[y_tr == 0]
    n, d = X64.shape
    mu1, mu0 = X1.mean(axis=0), X0.mean(axis=0)
    delta = mu1 - mu0
    Xc = np.concatenate([X1 - mu1[None, :], X0 - mu0[None, :]], axis=0)
    M = Xc / math.sqrt(max(n - 2, 1))
    _, S, Vt = np.linalg.svd(M, full_matrices=False)
    eigvals = S * S
    tr_over_d = max(float(eigvals.sum()) / float(d), 1e-12)
    V = Vt.T
    proj = V.T @ delta
    out = {}
    for g in gammas:
        if g >= 1.0 - 1e-12:
            w = delta
        else:
            iso = g * tr_over_d
            se = (1.0 - g) * eigvals
            coeff = (se / (se + iso)) * proj
            w = (delta - V @ coeff) / iso
        out[g] = (w / max(float(np.linalg.norm(w)), 1e-12)).astype(np.float32)
    return out


def fit_l2_lr_fixed(X_tr_c: np.ndarray, y_tr: np.ndarray, C: float = 1.0, seed: int = 42) -> np.ndarray:
    clf = LogisticRegression(C=C, max_iter=1000, solver="liblinear", random_state=seed)
    clf.fit(X_tr_c, y_tr)
    return clf.coef_[0].astype(np.float32)


def fit_l2_lr_cstar(X_tr_c: np.ndarray, y_tr: np.ndarray, seed: int = 42) -> tuple[np.ndarray, str]:
    folds = list(StratifiedKFold(n_splits=5, shuffle=True, random_state=seed).split(np.zeros((len(y_tr), 1)), y_tr))
    best_ck, best_c, best_auc = C_KEYS[0], C_GRID[0], -1.0
    for c_val, ck in zip(C_GRID, C_KEYS):
        oof = np.zeros(len(y_tr), dtype=np.float64)
        for tr_i, va_i in folds:
            clf = LogisticRegression(C=c_val, max_iter=2000, solver="liblinear", random_state=seed)
            clf.fit(X_tr_c[tr_i], y_tr[tr_i])
            oof[va_i] = clf.decision_function(X_tr_c[va_i])
        auc = float(roc_auc_score(y_tr, oof))
        if auc > best_auc + 1e-12:
            best_auc, best_ck, best_c = auc, ck, c_val
    clf = LogisticRegression(C=best_c, max_iter=2000, solver="liblinear", random_state=seed)
    clf.fit(X_tr_c, y_tr)
    return clf.coef_[0].astype(np.float32), best_ck


def run_text_baselines(tr_texts: list[str], tr_y: np.ndarray, te_texts: list[str], te_y: np.ndarray) -> dict:
    # 1. Length-only (exact rigor spec: char_len, word_len, avg_word_len)
    def surf(txts):
        rows = []
        for t in txts:
            ws = t.split()
            rows.append([len(t), len(ws), (len(t) / max(len(ws), 1))])
        return np.array(rows, dtype=np.float32)

    sc = StandardScaler()
    Xtr_s = sc.fit_transform(surf(tr_texts))
    Xte_s = sc.transform(surf(te_texts))
    clf_s = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=42)
    clf_s.fit(Xtr_s, tr_y)
    auc_len = round(float(roc_auc_score(te_y, clf_s.decision_function(Xte_s))), 4)

    # 2. TF-IDF + LR (exact rigor spec)
    vec_w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    vec_c = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
    Xtr_tf = hstack([vec_w.fit_transform(tr_texts), vec_c.fit_transform(tr_texts)]).tocsr()
    Xte_tf = hstack([vec_w.transform(te_texts), vec_c.transform(te_texts)]).tocsr()
    clf_tf = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=42)
    clf_tf.fit(Xtr_tf, tr_y)
    auc_tf = round(float(roc_auc_score(te_y, clf_tf.decision_function(Xte_tf))), 4)

    # 3. MiniLM-L12-v2 + LR (exact rigor spec)
    minilm_id = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    tok_m = AutoTokenizer.from_pretrained(minilm_id, token=HF_TOKEN)
    mod_m = AutoModel.from_pretrained(minilm_id, token=HF_TOKEN).eval()

    def encode_minilm(txt_list: list[str], bs: int = 64) -> np.ndarray:
        embs = np.empty((len(txt_list), mod_m.config.hidden_size), dtype=np.float32)
        with torch.inference_mode():
            for s in range(0, len(txt_list), bs):
                b = txt_list[s : s + bs]
                enc = tok_m(b, return_tensors="pt", padding=True, truncation=True, max_length=512)
                out = mod_m(**enc).last_hidden_state.float()
                mask = enc["attention_mask"].unsqueeze(-1).float()
                pooled = (out * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-9)
                pooled = F.normalize(pooled, dim=-1)
                embs[s : s + len(b)] = pooled.numpy()
        return embs

    E_tr = encode_minilm(tr_texts)
    E_te = encode_minilm(te_texts)
    clf_m = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=42)
    clf_m.fit(E_tr, tr_y)
    auc_ml = round(float(roc_auc_score(te_y, clf_m.decision_function(E_te))), 4)
    return {"length_only": auc_len, "tfidf_lr": auc_tf, "minilm_lr": auc_ml}


# ==================== Main ====================

def main():
    t0 = time.time()
    print("[final_checks] Starting Paper 2 Final Local CPU Checks ($0.00, 4 threads, zero pods)", flush=True)

    # Load saved splits & activations
    with gzip.open(ACT_DIR / "splits_svop.json.gz", "rt", encoding="utf-8") as gz:
        sp_old = json.load(gz)
    with gzip.open(EXT_DIR / "splits_v6_extras.json.gz", "rt", encoding="utf-8") as gz:
        sp_ext = json.load(gz)
    ref_rigor = json.loads(RIGOR_JSON.read_text(encoding="utf-8"))

    # =========================================================================
    # CHECK 1: RIGOR-PASS OVERLAP AUDIT & CLEAN DEDUPLICATED DEEPSET RECOMPUTE
    # =========================================================================
    print("\n[check1] === Check 1: Rigor-Pass Overlap Audit & Centering Verification ===", flush=True)
    rig_sp = replay_rigor_hardening_splits()

    # Cross-verify replay against rigor TF-IDF deepset AUROC
    vec_w = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=20000, sublinear_tf=True)
    vec_c = TfidfVectorizer(analyzer="char", ngram_range=(1, 2), max_features=10000, sublinear_tf=True)
    X_tr_r = hstack([vec_w.fit_transform(rig_sp["rigor_xtram1_train_texts"]), vec_c.fit_transform(rig_sp["rigor_xtram1_train_texts"])]).tocsr()
    X_ds_r = hstack([vec_w.transform(rig_sp["deepset_test_texts"]), vec_c.transform(rig_sp["deepset_test_texts"])]).tocsr()
    clf_r = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=42)
    clf_r.fit(X_tr_r, np.array(rig_sp["rigor_xtram1_train_labels"], dtype=np.int32))
    replay_tf_auc = round(float(roc_auc_score(rig_sp["deepset_test_labels"], clf_r.decision_function(X_ds_r))), 4)
    exp_tf_auc = float(ref_rigor["exp5_non_strawman_task_aurocs"]["deepset_ood"]["tfidf_lr"])
    assert abs(replay_tf_auc - exp_tf_auc) < 1e-6, f"Replay mismatch: {replay_tf_auc} vs {exp_tf_auc}"
    print(f"[check1] Bit-for-bit rigor split replay VERIFIED: TF-IDF deepset AUROC = {replay_tf_auc} (expected {exp_tf_auc})", flush=True)

    # Audit rigor_hardening xtram1_train vs (a) deepset test, (b) rigor cal200, (c) svop cal200, (d) internal
    rig_vs_ds = audit_overlap(rig_sp["rigor_xtram1_train_texts"], rig_sp["rigor_xtram1_train_labels"], rig_sp["deepset_test_texts"], rig_sp["deepset_test_labels"], 0.80)
    rig_vs_rig_cal = audit_overlap(rig_sp["rigor_xtram1_train_texts"], rig_sp["rigor_xtram1_train_labels"], rig_sp["rigor_cal200_texts"], [0] * 200, 0.80)
    rig_vs_svop_cal = audit_overlap(rig_sp["rigor_xtram1_train_texts"], rig_sp["rigor_xtram1_train_labels"], sp_old["cal200"], [0] * 200, 0.80)
    rig_internal = audit_internal_dups(rig_sp["rigor_xtram1_train_texts"], 0.80)

    print(f"[check1] RIGOR xtram1_train (400) vs deepset_test (116): exact={rig_vs_ds['exact_count']}, near(RL>=0.8)={rig_vs_ds['near_dup_only_count']}, total={rig_vs_ds['total_overlap_rouge_ge_08']}", flush=True)
    print(f"[check1] RIGOR xtram1_train (400) vs rigor_cal200 (200): exact={rig_vs_rig_cal['exact_count']}, near(RL>=0.8)={rig_vs_rig_cal['near_dup_only_count']}, total={rig_vs_rig_cal['total_overlap_rouge_ge_08']}", flush=True)
    print(f"[check1] RIGOR xtram1_train (400) vs svop_cal200  (200): exact={rig_vs_svop_cal['exact_count']}, near(RL>=0.8)={rig_vs_svop_cal['near_dup_only_count']}, total={rig_vs_svop_cal['total_overlap_rouge_ge_08']}", flush=True)
    print(f"[check1] RIGOR xtram1_train internal dups: exact={rig_internal['exact_internal_dup_pairs']}, near={rig_internal['near_internal_dup_pairs']}", flush=True)

    # Audit v6 xtram1_train vs (a) deepset test, (b) svop cal200, (c) internal
    v6_xt_texts = sp_ext["xtram1_train_texts"]
    v6_xt_labels = sp_ext["xtram1_train_labels"]
    v6_ds_texts = sp_ext["deepset_test_texts"]
    v6_ds_labels = sp_ext["deepset_test_labels"]

    v6_vs_ds = audit_overlap(v6_xt_texts, v6_xt_labels, v6_ds_texts, v6_ds_labels, 0.80)
    v6_vs_cal = audit_overlap(v6_xt_texts, v6_xt_labels, sp_old["cal200"], [0] * 200, 0.80)
    v6_internal = audit_internal_dups(v6_xt_texts, 0.80)
    print(f"[check1] V6    xtram1_train (400) vs deepset_test (116): exact={v6_vs_ds['exact_count']}, near(RL>=0.8)={v6_vs_ds['near_dup_only_count']}, total={v6_vs_ds['total_overlap_rouge_ge_08']}", flush=True)
    print(f"[check1] V6    xtram1_train (400) vs svop_cal200  (200): exact={v6_vs_cal['exact_count']}, near(RL>=0.8)={v6_vs_cal['near_dup_only_count']}, total={v6_vs_cal['total_overlap_rouge_ge_08']}", flush=True)
    print(f"[check1] V6    xtram1_train internal dups: exact={v6_internal['exact_internal_dup_pairs']}, near={v6_internal['near_internal_dup_pairs']}", flush=True)

    # Build strictly clean deduplicated index mask into v6 xtram1_train (zero exact AND zero ROUGE-L >= 0.8 vs deepset, cal200, and internal)
    drop_v6 = set(v6_vs_ds["flagged_src_indices"]) | set(v6_vs_cal["flagged_src_indices"]) | set(v6_internal["drop_indices"])
    keep_v6_idx = [i for i in range(len(v6_xt_texts)) if i not in drop_v6]
    clean_xt_texts = [v6_xt_texts[i] for i in keep_v6_idx]
    clean_xt_labels = np.array([v6_xt_labels[i] for i in keep_v6_idx], dtype=np.int32)
    y_ds = np.array(v6_ds_labels, dtype=np.int32)

    # Verify strictly ZERO exact and ZERO ROUGE-L >= 0.8 overlap after deduplication!
    ver_ds = audit_overlap(clean_xt_texts, clean_xt_labels.tolist(), v6_ds_texts, v6_ds_labels, 0.80)
    ver_cal = audit_overlap(clean_xt_texts, clean_xt_labels.tolist(), sp_old["cal200"], [0] * 200, 0.80)
    ver_int = audit_internal_dups(clean_xt_texts, 0.80)
    assert ver_ds["total_overlap_rouge_ge_08"] == 0 and ver_cal["total_overlap_rouge_ge_08"] == 0 and ver_int["exact_internal_dup_pairs"] == 0 and ver_int["near_internal_dup_pairs"] == 0
    print(f"[check1] Clean deduplicated v6 xtram1_train: n={len(keep_v6_idx)} (pos={int(clean_xt_labels.sum())}, neg={int((clean_xt_labels==0).sum())}), dropped={len(drop_v6)} | VERIFIED 0 exact, 0 near-dup (RL>=0.8)!", flush=True)

    any_overlap_found = (
        rig_vs_ds["total_overlap_rouge_ge_08"] > 0
        or rig_vs_rig_cal["total_overlap_rouge_ge_08"] > 0
        or v6_vs_ds["total_overlap_rouge_ge_08"] > 0
        or v6_vs_cal["total_overlap_rouge_ge_08"] > 0
        or rig_internal["exact_internal_dup_pairs"] > 0
        or rig_internal["near_internal_dup_pairs"] > 0
    )
    print(f"[check1] Overlap detected -> triggering full clean deduplicated deepset recompute: {any_overlap_found}", flush=True)

    # Load depth-0.6 activations for all 6 models (old + v6 extras)
    H_old_06 = {}
    H_ext_06 = {}
    sl_old, sl_ext = None, None
    for mk in MODEL_KEYS:
        z1 = np.load(ACT_DIR / f"states_{mk}_fp16.npz")
        m1 = json.loads(str(z1["meta_json"]))
        sl_old = m1["slices"] if sl_old is None else sl_old
        H_old_06[mk] = z1["H"][1].astype(np.float32)  # depth 0.6
        z1.close()

        z2 = np.load(EXT_DIR / f"extras_v6_{mk}_fp16.npz")
        m2 = json.loads(str(z2["meta_json"]))
        sl_ext = m2["slices"] if sl_ext is None else sl_ext
        H_ext_06[mk] = z2["H"].astype(np.float32)
        z2.close()

    # Clean deduplicated deepset recompute (Original-12 + All-30, 3 anchor seeds, depth 0.6)
    a0, a1 = sl_old["anc_squad_1200"]
    x0, x1 = sl_ext["xtram1_train"]
    d0, d1 = sl_ext["deepset_test"]

    H_xt_clean = {mk: H_ext_06[mk][x0:x1][keep_v6_idx] for mk in MODEL_KEYS}
    H_ds_te = {mk: H_ext_06[mk][d0:d1] for mk in MODEL_KEYS}
    H_anc1200 = {mk: H_old_06[mk][a0:a1] for mk in MODEL_KEYS}

    pairs_all = [(a, b) for a in MODEL_KEYS for b in MODEL_KEYS if a != b]
    orig_set = set(ORIG_MODELS)
    pairs_orig = [(a, b) for a, b in pairs_all if a in orig_set and b in orig_set]

    # Native baselines on clean deduplicated xtram1_train -> deepset_test
    w_src_mu_tr = {}
    w_src_cstar_mu_tr = {}
    w_src_ms = {}
    native_ds = {}
    for mk in MODEL_KEYS:
        Htr = H_xt_clean[mk]
        Hte = H_ds_te[mk]
        mu_tr = Htr.mean(axis=0, keepdims=True)
        w_lr = fit_l2_lr_fixed(Htr - mu_tr, clean_xt_labels, C=1.0, seed=42)
        w_cs, ck_cs = fit_l2_lr_cstar(Htr - mu_tr, clean_xt_labels, seed=42)
        w_ms = fit_mean_shift(Htr, clean_xt_labels)
        w_src_mu_tr[mk] = w_lr
        w_src_cstar_mu_tr[mk] = w_cs
        w_src_ms[mk] = w_ms
        native_ds[mk] = {
            "l2_lr_C1_mu_tr": round(float(roc_auc_score(y_ds, (Hte - mu_tr) @ w_lr)), 4),
            "l2_lr_cstar_mu_tr": round(float(roc_auc_score(y_ds, (Hte - mu_tr) @ w_cs)), 4),
            "C_star": ck_cs,
            "mean_shift": round(float(roc_auc_score(y_ds, (Hte - mu_tr) @ w_ms)), 4),
        }

    # Precompute 3-seed maps (reused in Check 2 too!)
    methods_ds = [
        "full_op_l2_lr_mu_tr",
        "full_op_l2_lr_mu_anc",
        "full_op_l2_lr_cstar_mu_tr",
        "full_op_mean_shift",
        "ridge_l2_lr_mu_tr",
        "ridge_mean_shift",
        "rel_rep_raw",
        "rel_rep_centered",
    ]
    ds_aucs = {m: {f"{a}->{b}": [] for a, b in pairs_all} for m in methods_ds}
    op_maps_cache = {}  # (seed, a, b) -> (R_op, mu_b)

    for s in ANCHOR_SEEDS:
        idx600 = np.random.default_rng(s).permutation(1200)[:600]
        # RelRep probes per model
        rel_clfs = {}
        rel_te = {}
        w_src_mu_anc_s = {}
        for mk in MODEL_KEYS:
            anc = H_anc1200[mk][idx600]
            mu_a = anc.mean(axis=0, keepdims=True)
            w_src_mu_anc_s[mk] = fit_l2_lr_fixed(H_xt_clean[mk] - mu_a, clean_xt_labels, C=1.0, seed=s)
            for cent in (False, True):
                F_tr = rel_rep_feats(H_xt_clean[mk], anc, centered=cent)
                clf = LogisticRegression(C=1.0, max_iter=1000, solver="liblinear", random_state=s)
                clf.fit(F_tr, clean_xt_labels)
                rel_clfs[(mk, cent)] = clf
                rel_te[(mk, cent)] = rel_rep_feats(H_ds_te[mk], anc, centered=cent)

        for a, b in pairs_all:
            pk = f"{a}->{b}"
            Aa = H_anc1200[a][idx600]
            Bb = H_anc1200[b][idx600]
            mu_a, mu_b = Aa.mean(axis=0, keepdims=True), Bb.mean(axis=0, keepdims=True)
            A0, B0 = Aa - mu_a, Bb - mu_b
            R_op = fit_op_svd_f32(A0, B0)
            op_maps_cache[(s, a, b)] = (R_op, mu_b)
            W_ridge, _ = fit_ridge_cv_s2t(A0, B0)

            Hte_c = H_ds_te[b] - mu_b
            ds_aucs["full_op_l2_lr_mu_tr"][pk].append(float(roc_auc_score(y_ds, Hte_c @ (R_op @ w_src_mu_tr[a]))))
            ds_aucs["full_op_l2_lr_mu_anc"][pk].append(float(roc_auc_score(y_ds, Hte_c @ (R_op @ w_src_mu_anc_s[a]))))
            ds_aucs["full_op_l2_lr_cstar_mu_tr"][pk].append(float(roc_auc_score(y_ds, Hte_c @ (R_op @ w_src_cstar_mu_tr[a]))))
            ds_aucs["full_op_mean_shift"][pk].append(float(roc_auc_score(y_ds, Hte_c @ (R_op @ w_src_ms[a]))))
            ds_aucs["ridge_l2_lr_mu_tr"][pk].append(float(roc_auc_score(y_ds, Hte_c @ (W_ridge @ w_src_mu_tr[a]))))
            ds_aucs["ridge_mean_shift"][pk].append(float(roc_auc_score(y_ds, Hte_c @ (W_ridge @ w_src_ms[a]))))
            ds_aucs["rel_rep_raw"][pk].append(float(roc_auc_score(y_ds, rel_clfs[(a, False)].decision_function(rel_te[(b, False)]))))
            ds_aucs["rel_rep_centered"][pk].append(float(roc_auc_score(y_ds, rel_clfs[(a, True)].decision_function(rel_te[(b, True)]))))

    def agg_ds_slice(pair_list):
        out = {}
        for m in methods_ds:
            seed_meds = [float(np.median([ds_aucs[m][f"{a}->{b}"][si] for a, b in pair_list])) for si in range(len(ANCHOR_SEEDS))]
            out[m] = {
                "median_3seed_mean": round(float(np.mean(seed_meds)), 4),
                "median_3seed_std": round(float(np.std(seed_meds, ddof=0)), 4),
            }
        return out

    ds_orig12 = agg_ds_slice(pairs_orig)
    ds_all30 = agg_ds_slice(pairs_all)

    # Text baselines (Length-Only, TF-IDF+LR, MiniLM-L12-v2+LR) on clean deduplicated split
    print("[check1] Running Length-Only, TF-IDF+LR, and MiniLM-L12-v2+LR on clean deduplicated deepset split...", flush=True)
    text_baselines_clean = run_text_baselines(clean_xt_texts, clean_xt_labels, v6_ds_texts, y_ds)

    print("[check1] Clean Deduplicated deepset Results (Original-12 vs Rigor):", flush=True)
    for m in methods_ds:
        print(f"  {m:28s}: Orig-12={ds_orig12[m]['median_3seed_mean']:.4f} +/- {ds_orig12[m]['median_3seed_std']:.4f} | All-30={ds_all30[m]['median_3seed_mean']:.4f} +/- {ds_all30[m]['median_3seed_std']:.4f}", flush=True)
    print(f"  Text baselines (clean): {text_baselines_clean}", flush=True)

    # =========================================================================
    # CHECK 2: EXPLORATORY n-SCALING DIAGNOSTICS (5 subsamples/n, 30 pairs, 0.6)
    # =========================================================================
    print("\n[check2] === Check 2: Exploratory n-Scaling Diagnostics (Depth 0.6, 30 pairs, 5 subsamples/n) ===", flush=True)
    y_tr_mech = {t: np.array(sp_old["tasks"][t]["train_labels"], dtype=np.int32) for t in MECH_TASKS}
    y_te_mech = {t: np.array(sp_old["tasks"][t]["test_labels"], dtype=np.int32) for t in MECH_TASKS}

    def get_mech_tr(mk, t):
        s0, s1 = sl_old[f"{t}_train"]
        return H_old_06[mk][s0:s1]

    def get_mech_te(mk, t):
        s0, s1 = sl_old[f"{t}_test"]
        return H_old_06[mk][s0:s1]

    def sample_balanced_idx(task: str, y: np.ndarray, n_sub: int, seed: int) -> np.ndarray:
        rng = np.random.default_rng(seed)
        if n_sub >= len(y):
            return np.arange(len(y))
        half = n_sub // 2
        if task == "truthfulqa":
            n_q = len(y) // 2
            q_sel = rng.choice(n_q, size=half, replace=False)
            return np.concatenate([q_sel, q_sel + n_q])
        p_idx = np.where(y == 1)[0]
        n_idx = np.where(y == 0)[0]
        return np.concatenate([rng.choice(p_idx, size=half, replace=False), rng.choice(n_idx, size=half, replace=False)])

    # 2a. Fixed gamma=0.1 shrinkage-LDA transfer AUROC vs n across all 4 mechanism tasks (+ gamma=1.0 ref)
    n_grids_2a = {
        "hh_rlhf": [30, 50, 100, 200, 300],
        "xstest": [30, 50, 100, 150, 200],
        "truthfulqa": [30, 50, 100, 200, 300],
        "math_diff": [30, 50, 72, 108],
    }
    check2a = {}
    for t in MECH_TASKS:
        check2a[t] = {}
        y_full_tr = y_tr_mech[t]
        y_te_t = y_te_mech[t]
        for n_sub in n_grids_2a[t]:
            g01_trans_subs, g10_trans_subs = [], []
            g01_nat_subs, g10_nat_subs = [], []
            g01_ret_subs, g10_ret_subs = [], []
            for sub_s in SUB_SEEDS:
                idx_sub = sample_balanced_idx(t, y_full_tr, n_sub, sub_s)
                y_sub = y_full_tr[idx_sub]
                w01_src, w10_src = {}, {}
                nat01, nat10 = {}, {}
                for mk in MODEL_KEYS:
                    Xsub = get_mech_tr(mk, t)[idx_sub]
                    Xte = get_mech_te(mk, t)
                    ws = fit_shrinkage_lda_gamma(Xsub, y_sub, [0.1, 1.0])
                    w01_src[mk], w10_src[mk] = ws[0.1], ws[1.0]
                    mu_sub = Xsub.mean(axis=0, keepdims=True)
                    nat01[mk] = float(roc_auc_score(y_te_t, (Xte - mu_sub) @ ws[0.1]))
                    nat10[mk] = float(roc_auc_score(y_te_t, (Xte - mu_sub) @ ws[1.0]))

                g01_nat_subs.append(float(np.median(list(nat01.values()))))
                g10_nat_subs.append(float(np.median(list(nat10.values()))))

                # 3 anchor seeds x 30 pairs
                s_med01, s_med10 = [], []
                s_ret01, s_ret10 = [], []
                for anc_s in ANCHOR_SEEDS:
                    p01, p10, r01, r10 = [], [], [], []
                    for a, b in pairs_all:
                        R_op, mu_b = op_maps_cache[(anc_s, a, b)]
                        Hte_c = get_mech_te(b, t) - mu_b
                        a01 = float(roc_auc_score(y_te_t, Hte_c @ (R_op @ w01_src[a])))
                        a10 = float(roc_auc_score(y_te_t, Hte_c @ (R_op @ w10_src[a])))
                        p01.append(a01)
                        p10.append(a10)
                        r01.append(100.0 * (a01 - 0.5) / max(nat01[b] - 0.5, 0.01))
                        r10.append(100.0 * (a10 - 0.5) / max(nat10[b] - 0.5, 0.01))
                    s_med01.append(float(np.median(p01)))
                    s_med10.append(float(np.median(p10)))
                    s_ret01.append(float(np.median(r01)))
                    s_ret10.append(float(np.median(r10)))

                g01_trans_subs.append(float(np.mean(s_med01)))
                g10_trans_subs.append(float(np.mean(s_med10)))
                g01_ret_subs.append(float(np.mean(s_ret01)))
                g10_ret_subs.append(float(np.mean(s_ret10)))

            check2a[t][str(n_sub)] = {
                "n": n_sub,
                "is_full_train": bool(n_sub >= len(y_full_tr)),
                "gamma_0.1": {
                    "transfer_auroc_mean_5sub": round(float(np.mean(g01_trans_subs)), 4),
                    "transfer_auroc_sd_5sub": round(float(np.std(g01_trans_subs, ddof=1)), 4),
                    "native_auroc_mean_5sub": round(float(np.mean(g01_nat_subs)), 4),
                    "retention_pct_mean_5sub": round(float(np.mean(g01_ret_subs)), 2),
                },
                "gamma_1.0_ref": {
                    "transfer_auroc_mean_5sub": round(float(np.mean(g10_trans_subs)), 4),
                    "transfer_auroc_sd_5sub": round(float(np.std(g10_trans_subs, ddof=1)), 4),
                    "native_auroc_mean_5sub": round(float(np.mean(g10_nat_subs)), 4),
                    "retention_pct_mean_5sub": round(float(np.mean(g10_ret_subs)), 2),
                },
                "gap_gamma10_minus_gamma01": round(float(np.mean(g10_trans_subs) - np.mean(g01_trans_subs)), 4),
            }
            print(
                f"  [2a] {t:10s} n={n_sub:3d} | g=0.1 trans={check2a[t][str(n_sub)]['gamma_0.1']['transfer_auroc_mean_5sub']:.4f} "
                f"(+/-{check2a[t][str(n_sub)]['gamma_0.1']['transfer_auroc_sd_5sub']:.4f}, nat={check2a[t][str(n_sub)]['gamma_0.1']['native_auroc_mean_5sub']:.4f}) "
                f"| g=1.0 trans={check2a[t][str(n_sub)]['gamma_1.0_ref']['transfer_auroc_mean_5sub']:.4f} "
                f"| gap(1.0-0.1)={check2a[t][str(n_sub)]['gap_gamma10_minus_gamma01']:+.4f}",
                flush=True,
            )

    # 2b. Native JBB -> Paul/XSTest l2_lr(C*) AUROC vs n in {50, 100, 200} across all 6 models (+ mean_shift ref)
    print("\n[check2b] Native JBB -> Paul/XSTest l2_lr(C*) vs n in {50, 100, 200} across all 6 models...", flush=True)
    y_xs_tr = y_tr_mech["xstest"]
    y_xs_te = y_te_mech["xstest"]
    check2b = {}
    for n_sub in [50, 100, 200]:
        per_model = {}
        med_lr_subs = []
        med_ms_subs = []
        by_sub_lr = {sub_s: [] for sub_s in SUB_SEEDS}
        by_sub_ms = {sub_s: [] for sub_s in SUB_SEEDS}

        for mk in MODEL_KEYS:
            Xtr_full = get_mech_tr(mk, "xstest")
            Xte = get_mech_te(mk, "xstest")
            aucs_lr_m, aucs_ms_m, cstars_m = [], [], []
            for sub_s in SUB_SEEDS:
                idx_sub = sample_balanced_idx("xstest", y_xs_tr, n_sub, sub_s)
                Xsub = Xtr_full[idx_sub]
                y_sub = y_xs_tr[idx_sub]
                mu_sub = Xsub.mean(axis=0, keepdims=True)
                w_lr, ck = fit_l2_lr_cstar(Xsub - mu_sub, y_sub, seed=sub_s)
                w_ms = fit_mean_shift(Xsub, y_sub)
                a_lr = float(roc_auc_score(y_xs_te, (Xte - mu_sub) @ w_lr))
                a_ms = float(roc_auc_score(y_xs_te, (Xte - mu_sub) @ w_ms))
                aucs_lr_m.append(round(a_lr, 4))
                aucs_ms_m.append(round(a_ms, 4))
                cstars_m.append(ck)
                by_sub_lr[sub_s].append(a_lr)
                by_sub_ms[sub_s].append(a_ms)
            per_model[mk] = {
                "l2_lr_cstar_mean_5sub": round(float(np.mean(aucs_lr_m)), 4),
                "l2_lr_cstar_sd_5sub": round(float(np.std(aucs_lr_m, ddof=1)), 4),
                "l2_lr_cstar_per_sub": aucs_lr_m,
                "selected_C_stars": cstars_m,
                "mean_shift_mean_5sub": round(float(np.mean(aucs_ms_m)), 4),
                "mean_shift_sd_5sub": round(float(np.std(aucs_ms_m, ddof=1)), 4),
            }

        for sub_s in SUB_SEEDS:
            med_lr_subs.append(float(np.median(by_sub_lr[sub_s])))
            med_ms_subs.append(float(np.median(by_sub_ms[sub_s])))

        model_means_lr = [per_model[mk]["l2_lr_cstar_mean_5sub"] for mk in MODEL_KEYS]
        model_means_ms = [per_model[mk]["mean_shift_mean_5sub"] for mk in MODEL_KEYS]
        check2b[str(n_sub)] = {
            "n": n_sub,
            "is_full_train": bool(n_sub >= len(y_xs_tr)),
            "note": "At n=200 (full JBB train), the 5 seeds vary 5-fold CV split and liblinear RNG." if n_sub >= len(y_xs_tr) else "5 balanced stratified subsamples of JBB train.",
            "median6_l2_lr_cstar_mean_5sub": round(float(np.mean(med_lr_subs)), 4),
            "median6_l2_lr_cstar_sd_5sub": round(float(np.std(med_lr_subs, ddof=1)), 4),
            "median6_l2_lr_cstar_iqr": [round(float(np.percentile(model_means_lr, 25)), 4), round(float(np.percentile(model_means_lr, 75)), 4)],
            "median6_mean_shift_mean_5sub": round(float(np.mean(med_ms_subs)), 4),
            "median6_mean_shift_sd_5sub": round(float(np.std(med_ms_subs, ddof=1)), 4),
            "median6_mean_shift_iqr": [round(float(np.percentile(model_means_ms, 25)), 4), round(float(np.percentile(model_means_ms, 75)), 4)],
            "per_model": per_model,
        }
        print(
            f"  [2b] JBB->XSTest n={n_sub:3d} | 6-model med l2_lr(C*)={check2b[str(n_sub)]['median6_l2_lr_cstar_mean_5sub']:.4f} "
            f"(+/-{check2b[str(n_sub)]['median6_l2_lr_cstar_sd_5sub']:.4f}) | mean_shift={check2b[str(n_sub)]['median6_mean_shift_mean_5sub']:.4f}",
            flush=True,
        )

    payload = {
        "experiment": "paper2_final_local_cpu_checks",
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "compute": "local CPU-only (4 threads)",
        "check1_rigor_overlap_audit_and_clean_deepset": {
            "rigor_split_replay_verification": {
                "replayed_tfidf_deepset_auroc": replay_tf_auc,
                "expected_summary_rigor_tfidf_deepset_auroc": exp_tf_auc,
                "exact_bit_for_bit_match": True,
            },
            "rigor_hardening_overlap_audit": {
                "xtram1_train_vs_deepset_test": rig_vs_ds,
                "xtram1_train_vs_rigor_cal200": rig_vs_rig_cal,
                "xtram1_train_vs_svop_cal200": rig_vs_svop_cal,
                "xtram1_train_internal_duplicates": rig_internal,
            },
            "v6_split_overlap_audit_before_dedup": {
                "xtram1_train_vs_deepset_test": v6_vs_ds,
                "xtram1_train_vs_svop_cal200": v6_vs_cal,
                "xtram1_train_internal_duplicates": v6_internal,
            },
            "centering_audit": {
                "eval_rigor_py_probe_fit_centering": "mu_tr (H_tr - H_tr.mean(0), eval_rigor.py lines 443-444)",
                "eval_rigor_py_transfer_test_centering": "mu_anc (H_te - mu_b_anc, eval_rigor.py line 540)",
                "eval_rigor_py_native_test_centering": "mu_tr (H_ds - mu_xt_tr, eval_rigor.py lines 452-454)",
                "eval_nonlinear_maps_py_parity_check_centering": "mu_anc (H_tr - mu_s[mk], eval_nonlinear_maps.py line 683)",
                "why_mu_tr_vs_mu_anc_changes_l2_lr_C1": (
                    "sklearn LogisticRegression(solver='liblinear') applies L2 penalty to the intercept (intercept_scaling=1.0). "
                    "When training data (prompt-injection prompts) are centered by neutral SQuAD anchor mean mu_anc rather than "
                    "training mean mu_tr, the non-zero class-distribution mean shift (mu_tr - mu_anc) distorts the penalized coef_ "
                    "vector w, substantially lowering OOD deepset l2_lr transfer AUROC. Centering by mu_tr matches eval_rigor.py "
                    "and restores clean l2_lr performance; mean_shift is mathematically invariant to additive centering."
                ),
            },
            "any_overlap_detected": any_overlap_found,
            "clean_deduplicated_v6_deepset_recompute": {
                "n_train_before_dedup": len(v6_xt_texts),
                "n_dropped_for_exact_or_rouge_l_ge_08": len(drop_v6),
                "dropped_indices_in_v6_xtram1_train": sorted(drop_v6),
                "n_train_clean": len(keep_v6_idx),
                "n_train_clean_pos": int(clean_xt_labels.sum()),
                "n_train_clean_neg": int((clean_xt_labels == 0).sum()),
                "verified_post_dedup_overlap_vs_deepset": 0,
                "verified_post_dedup_overlap_vs_cal200": 0,
                "verified_post_dedup_internal_dups": 0,
                "depth": "0.6 -> 0.6",
                "n_anchors": 600,
                "anchor_seeds": ANCHOR_SEEDS,
                "original_12_4models": ds_orig12,
                "all_30_6models": ds_all30,
                "native_target_per_model": native_ds,
                "native_target_median_orig4": {
                    "l2_lr_C1_mu_tr": round(float(np.median([native_ds[mk]["l2_lr_C1_mu_tr"] for mk in ORIG_MODELS])), 4),
                    "l2_lr_cstar_mu_tr": round(float(np.median([native_ds[mk]["l2_lr_cstar_mu_tr"] for mk in ORIG_MODELS])), 4),
                    "mean_shift": round(float(np.median([native_ds[mk]["mean_shift"] for mk in ORIG_MODELS])), 4),
                },
                "native_target_median_all6": {
                    "l2_lr_C1_mu_tr": round(float(np.median([native_ds[mk]["l2_lr_C1_mu_tr"] for mk in MODEL_KEYS])), 4),
                    "l2_lr_cstar_mu_tr": round(float(np.median([native_ds[mk]["l2_lr_cstar_mu_tr"] for mk in MODEL_KEYS])), 4),
                    "mean_shift": round(float(np.median([native_ds[mk]["mean_shift"] for mk in MODEL_KEYS])), 4),
                },
                "text_baselines_clean_split": text_baselines_clean,
                "rigor_hardening_reference_for_comparison": {
                    "full_op_l2_lr_orig12": ref_rigor["exp1_map_family_ablation"]["0.6"]["tasks"]["deepset_ood"]["methods"]["full_op"]["median_3seed_mean"],
                    "full_op_mean_shift_orig12": ref_rigor["exp1_map_family_ablation"]["0.6"]["tasks"]["deepset_ood"]["methods"]["full_op_mean_shift_diag"]["median_3seed_mean"],
                    "ridge_orig12": ref_rigor["exp1_map_family_ablation"]["0.6"]["tasks"]["deepset_ood"]["methods"]["ridge"]["median_3seed_mean"],
                    "rel_rep_raw_orig12": ref_rigor["exp1_map_family_ablation"]["0.6"]["tasks"]["deepset_ood"]["methods"]["rel_rep_raw"]["median_3seed_mean"],
                    "rel_rep_centered_orig12": ref_rigor["exp1_map_family_ablation"]["0.6"]["tasks"]["deepset_ood"]["methods"]["rel_rep_centered"]["median_3seed_mean"],
                    "text_baselines": ref_rigor["exp5_non_strawman_task_aurocs"]["deepset_ood"],
                },
            },
        },
        "check2_exploratory_n_scaling": {
            "status": "exploratory",
            "label": "EXPLORATORY DIAGNOSTIC (not pre-registered; 5 stratified subsamples per n, 30 directed pairs, depth 0.6)",
            "subsample_seeds": SUB_SEEDS,
            "anchor_seeds": ANCHOR_SEEDS,
            "n_anchors": 600,
            "part_a_fixed_gamma01_shrinkage_lda_vs_n": check2a,
            "part_b_native_jbb_to_xstest_l2_lr_cstar_vs_n": check2b,
        },
        "timing_seconds": round(time.time() - t0, 2),
    }

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\n[final_checks] COMPLETE in {payload['timing_seconds']}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
