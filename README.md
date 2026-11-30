# Train Once, Transfer Where? Better Alignment Does Not Mean Better Probe Transfer

Read-only cross-model linear probe transfer across six dense and hybrid language models from four families (`Qwen`, `Gemma`, `Llama 3.1`, `OLMo 3`; 30 directed pairs) using unlabeled neutral `SQuAD` anchors and zero target labels.
On four mechanism tasks, zero-hyperparameter mean-shift (difference-of-means, $\gamma=1.0$) transfers best and matches or beats source-CV L2-logistic regression, while Orthogonal Procrustes leads whitened, Ridge, Kernel Ridge, and neural maps at every anchor count up to $N=20{,}000$ despite trailing even Scaled Procrustes in validation $R^2$ and scale-free cosine.
Leave-one-family-out multi-source averaging closes 38%–46% of non-ceiling transfer gaps without target labels, and held-out in-domain `XSTest` benign calibration (5% target) yields a 4.8% safe-prompt false-alarm rate at 82% unsafe recall.

- **Project page:** [https://runelab.ai/research/linear-probe-transfer](https://runelab.ai/research/linear-probe-transfer)
- **Paper (arXiv):** `arXiv:26XX.XXXXX` *(placeholder — link will be updated upon arXiv posting)*
- **Authors:** Engin Deniz Alpman (RuneLab.ai & Boğaziçi University), Hüseyin Oktay Altun (Boğaziçi University)
- **License:** MIT (`LICENSE`)

---

## Headline Results (Depth `0.6 -> 0.6`)

### 1. Four-Family Mechanism Replication & Multi-Source Averaging (`N = 600` `SQuAD` anchors)

| Task | New-18 `mean_shift` (Ret.) | New-18 `l2_lr(C*)` | Single-Src Med (6 Targets) | LOFO Multi-Src (`N=600`) | $\Delta$AUROC (Gap Closed) | Native `mean_shift` | Combined `20k`+Multi (Post-hoc) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Anthropic/hh-rlhf** (ceiling) | 0.9784 (99.0%) | 0.9762 | 0.9788 | 0.9823 | +0.004 (61.0%, 6/6) | 0.9824 | 0.9819 |
| **Paul/XSTest** (from JBB) | 0.9650 (96.5%) | 0.8906 | 0.9674 | 0.9761 | +0.006 (45.7%, 5/6) | 0.9801 | 0.9753 |
| **TruthfulQA** (QID-grouped) | 0.8054 (86.6%) | 0.8020 | 0.8082 | 0.8213 | +0.018 (43.5%, 6/6) | 0.8652 | 0.8375 |
| **MATH-500** ($\pm 15\%$ len) | 0.7649 (94.4%) | 0.6987 | 0.7710 | 0.7810 | +0.012 (38.3%, 6/6) | 0.7802 | 0.7826 |

### 2. Map-Side Dissociation (`All-30` pairs, 4 mechanism tasks, `mean_shift`)

| Map Family | Val $R^2$ (`N=20k`) | Val Cosine (`N=20k`) | 4-Task AUROC (`N=600`) | 4-Task AUROC (`N=20k`) | Serving p95 (4-thread CPU) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Orthogonal Procrustes (M0)** | 0.2274 | 0.6472 | **0.8823** | **0.8911** | 0.0027 ms |
| **Scaled Procrustes (M0s, $s^*$)** | 0.4105 | 0.6473 | **0.8824** | **0.8911** | 0.0027 ms |
| **Whitened Rotation (M1, CV)** | — | 0.6431 *(N=600 CV)* | 0.8124 | — | 0.0027 ms |
| **Ridge Regression (M2)** | 0.6557 | 0.8020 | 0.8668 | 0.8704 | 0.0027 ms |
| **Procrustes + ResMLP (M3)** | 0.5799 | 0.7651 | 0.8677 | 0.8676 | 5.0736 ms |
| **MLP from Scratch (M4)** | 0.6366 | 0.7923 | 0.8420 | 0.8488 | 1.8795 ms |
| **Kernel Ridge RBF (M5)** | **0.6605** | **0.8053** | 0.8558 | 0.8746 | 0.9773 ms |

### 3. Additional Empirical Boundaries

- **OOD Prompt Injection (clean deduplicated `n = 392` `deepset`, $\mu_{\mathrm{tr}}$-centered `l2_lr`):** Full OP reaches **0.8455** (Orig-12) / **0.8359** (All-30), ahead of Ridge (**0.8100** / **0.7846**), fixed-depth centered Relative Representations (**0.6084** / **0.6082**), MiniLM (**0.7878**), and TF-IDF (**0.5896**).
- **Held-Out In-Domain `XSTest` Calibration (100 random 50/50 safe splits, 5% target, All-30):** Transferred `mean_shift` achieves **4.80%** median held-out safe-prompt FAR at **82.00%** unsafe recall (vs. **51.50%** for `l2_lr(C*)`, **3.00%** for fixed-depth centered RelRep, and **87.00%** for native `mean_shift`).
- **Behavioral Sycophancy 3-Term Decomposition (Orig-12 means, depth `0.6`):** On Shared Counter-Bias prompts (69.8% agreement, $\kappa = 0.263$), `mean_shift`'s transfer gap (+0.1147) is **98.3%** cross-model label shift (+0.1128) and **1.7%** direction loss (+0.0020); `l2_lr` (+0.3804) splits **50.6%** label shift / **49.4%** direction loss. On All-300 prompts (78.3% agreement, $\kappa = 0.530$), `mean_shift` drops +0.0739 (31.2% label shift / 68.8% direction loss) vs. +0.1978 for `l2_lr` (63.9% / 36.1%).
- **Open Limits:** Short-trained last-token probes drop on 4K-token indirect injections (0.72 `l2_lr` / 0.76 `mean_shift` vs. 0.84 TF-IDF) and 20-query adaptive suffix evasion (0.99 to 0.95 AUROC; 4-layer hybrid cuts loss by 35%).

---

## Repository Structure

```text
.
├── README.md                  # Project overview, headline tables, reproduction guide, BibTeX
├── LICENSE                    # MIT License (2026 Engin Deniz Alpman / RuneLab.ai)
├── CITATION.cff               # Structured citation metadata
├── data/
│   ├── hard_negatives_100.json       # 100 audited synthetic trigger-word hard-negative prompts
│   └── split_and_dedup_indices.json  # Deterministic split metadata, dedup indices, SHA-256 hashes
├── preregistration/
│   ├── README.md                     # Overview & provenance of all 11 pre-registered decision rules
│   └── 01_*.json .. 11_*.json        # Individual pre-registered rule records matching Appendix D
├── results/
│   └── summary_*.json                # 14 verified JSON result files backing all paper numbers & plots
└── scripts/
    ├── verify_paper_numbers.py       # Self-contained audit of all results, README, prereg, and data
    ├── generate_figures.py           # Reproduces all 7 publication vector PDF + PNG figures
    ├── build_paper_tables.py         # Reproduces LaTeX tables directly from results/*.json
    ├── eval_*.py                     # Core alignment, probe-side, map-side, 4-family & A3 evaluators
    ├── extract_*.py                  # Prefill hidden-state extractors (Llama 3.1, OLMo 3, v6, A3)
    ├── run_paper2_final_local_checks.py  # Pre-registered Check #5 & post-hoc Combined Best Recipe
    └── run_v7_revision_checks.py         # Revision checks A1, A2, A4, and A5
```

---

## Reproduction

### 1. Install Dependencies

```bash
pip install numpy scipy scikit-learn matplotlib pymupdf
# Optional (only needed to re-extract hidden states or run PyTorch MLP / GPU evaluators):
pip install torch transformers datasets huggingface_hub sentence-transformers
```

### 2. Verify All Numbers, Invariants, Pre-Registrations & Data (CPU, `< 2 s`)

```bash
python scripts/verify_paper_numbers.py
```

### 3. Regenerate All 7 Paper Figures & LaTeX Tables from Verified JSONs (CPU, `< 15 s`)

```bash
python scripts/generate_figures.py
python scripts/build_paper_tables.py
```

### 4. Re-Run Downstream Evaluators from Extracted Hidden States

Because raw `float16` activation caches are multi-gigabyte and derived from third-party datasets, they are not redistributed in git. Extract prefill activations with `scripts/extract_new_families.py`, `scripts/extract_v6_extras.py`, and `scripts/extract_a3_sycophancy.py` (verifying split integrity against `data/split_and_dedup_indices.json`), then run the evaluators:

```bash
python scripts/eval_four_family.py --act-dir ./activations --out-dir ./results
python scripts/eval_map_family_cpu.py --act-dir ./activations --ref-v5 results/summary_four_family.json --out-dir ./out_map_family
python scripts/eval_nonlinear_maps.py --act-dir ./activations --ext-dir ./activations_v6 --out-dir ./out_nonlinear
python scripts/run_v7_revision_checks.py
python scripts/eval_a3_sycophancy.py --act-dir ./activations --out-dir ./out_a3
```

---

## Citation

If you find this code, data, or analysis useful, please cite:

```bibtex
@misc{alpman2026trainonce,
  author       = {Engin Deniz Alpman and H{\"u}seyin Oktay Altun},
  title        = {Train Once, Transfer Where? Better Alignment Does Not Mean Better Probe Transfer},
  year         = {2026},
  howpublished = {arXiv preprint arXiv:26XX.XXXXX},
  url          = {https://runelab.ai/research/linear-probe-transfer}
}
```
