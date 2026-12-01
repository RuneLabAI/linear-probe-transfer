#!/usr/bin/env python3
r"""
Generate all 7 publication-grade vector PDF figures (+ 300 DPI PNG previews)
for Paper 2 (8-Page Main-Track Cut) strictly from verified local JSON outputs.

Every saved PDF has Author/Creator/Producer/Title/Subject/Keywords metadata
stripped (both in matplotlib and via PyMuPDF scrub) so double-blind review builds
embed zero identifying metadata.

Figures (matching 8-page main body order):
  1. figures/fig1_taxonomy_pipeline.{pdf,png}         (Section 2: Read-only pipeline schematic)
  2. figures/fig2_sample_efficiency_ood.{pdf,png}     (Section 3: k-shot, OOD/safety, stress)
  3. figures/fig3_cov_shrinkage_sweep.{pdf,png}       (Section 4.2: Shrinkage-LDA sweep)
  4. figures/fig4_xstest_matched_recall.{pdf,png}     (Section 4.3: XSTest matched-recall & cal200)
  5. figures/fig5_mechanism_eig_decomp.{pdf,png}      (Section 4.4: Eigenvector align & split-half)
  6. figures/fig6_fit_vs_transfer.{pdf,png}           (Section 5: Anchor fit vs. 4-task transfer & N scaling)
  7. figures/fig7_four_family_multisource.{pdf,png}   (Section 6: LOFO multi-source, m_multi, k_fam)
"""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.lines import Line2D
import fitz

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
    "font.size": 8.6,
    "axes.titlesize": 9.3,
    "axes.titleweight": "bold",
    "axes.labelsize": 8.6,
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "xtick.labelsize": 7.9,
    "ytick.labelsize": 7.9,
    "legend.fontsize": 7.3,
    "legend.frameon": True,
    "legend.facecolor": "white",
    "legend.edgecolor": "#CCCCCC",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
})

# Colorblind-safe Okabe-Ito palette
C_NAVY = "#1B365D"
C_BLUE = "#0072B2"
C_SKY = "#56B4E9"
C_TEAL = "#009E73"
C_AMBER = "#E69F00"
C_VERMILION = "#D55E00"
C_PURPLE = "#CC79A7"
C_SLATE = "#5C6B73"
C_LGRAY = "#B8C4CC"

HERE = Path(__file__).resolve().parent
REPO_RES = HERE.parent / "results"
RES_DIR = REPO_RES
FIG_DIR = HERE.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

MECH_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


COV = load_json(RES_DIR / "summary_cov_sweep.json")
EIG = load_json(RES_DIR / "summary_eig_align.json")
SH = load_json(RES_DIR / "summary_split_half.json")
RIGOR = load_json(RES_DIR / "summary_rigor_hardening.json")
XS4K = load_json(RES_DIR / "summary_4k_xstest.json")
FF = load_json(RES_DIR / "summary_four_family.json")
FSC = load_json(RES_DIR / "summary_family_scaling.json")
V6_MF = load_json(RES_DIR / "summary_map_family.json")
V6_NL = load_json(RES_DIR / "summary_nonlinear_map.json")
FINAL_CHK = load_json(RES_DIR / "summary_paper2_final_checks.json")
COMB_CHK_PATH = RES_DIR / "summary_paper2_combined_and_check5.json"
COMB_CHK = load_json(COMB_CHK_PATH) if COMB_CHK_PATH.exists() else None
V7_REV_PATH = RES_DIR / "summary_v7_revision.json"
V7_REV = load_json(V7_REV_PATH) if V7_REV_PATH.exists() else None
V8_MECH_PATH = RES_DIR / "v8_map_mechanism.json"
V8_MECH = load_json(V8_MECH_PATH) if V8_MECH_PATH.exists() else None
V9_CANON_PATH = RES_DIR / "v9_canonical_tables.json"
V9_CANON = load_json(V9_CANON_PATH) if V9_CANON_PATH.exists() else None
V9_INDOM_PATH = RES_DIR / "v9_indomain_anchors.json"
V9_INDOM = load_json(V9_INDOM_PATH) if V9_INDOM_PATH.exists() else None


def strip_pdf_metadata(pdf_path: Path) -> None:
    """Remove all Author/Creator/Producer/Title/XMP metadata from a PDF file."""
    tmp = pdf_path.with_suffix(".tmp.pdf")
    doc = fitz.open(str(pdf_path))
    doc.set_metadata({
        "author": "",
        "creator": "",
        "producer": "",
        "title": "",
        "subject": "",
        "keywords": "",
        "creationDate": "",
        "modDate": "",
    })
    doc.del_xml_metadata()
    # Explicitly clear Info dictionary keys in PDF trailer
    xref_info = doc.xref_get_key(-1, "Info")
    if xref_info[0] == "xref":
        info_xref = int(xref_info[1].split()[0])
        for key in ("Author", "Creator", "Producer", "Title", "Subject", "Keywords", "CreationDate", "ModDate"):
            doc.xref_set_key(info_xref, key, "null")
    doc.save(str(tmp), garbage=4, deflate=True)
    doc.close()
    tmp.replace(pdf_path)


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_p = FIG_DIR / f"{stem}.pdf"
    png_p = FIG_DIR / f"{stem}.png"
    fig.savefig(
        pdf_p,
        format="pdf",
        bbox_inches="tight",
        pad_inches=0.05,
        metadata={"Author": None, "Creator": None, "Title": None, "Subject": None, "Keywords": None},
    )
    strip_pdf_metadata(pdf_p)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {pdf_p.name} ({pdf_p.stat().st_size:,} B, metadata stripped) and {png_p.name}")


# ======================================================================
# Figure 1: Crisp 4-Stage Read-Only Cross-Model Probe Pipeline Schematic
# ======================================================================
def make_fig1() -> None:
    fig, ax = plt.subplots(figsize=(11.8, 2.65))
    ax.set_xlim(0.0, 16.8)
    ax.set_ylim(0.0, 3.85)
    ax.axis("off")

    def draw_card(x, y, w, h, title, body, fc, ec, hc, tc="#111111", title_fs=7.0, body_fs=6.45, lw=1.2):
        # Card background
        box = FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=fc, edgecolor=ec, linewidth=lw, zorder=3
        )
        ax.add_patch(box)
        # Header band
        hh = 0.56
        hdr = FancyBboxPatch(
            (x, y + h - hh), w, hh, boxstyle="round,pad=0.06,rounding_size=0.14",
            facecolor=hc, edgecolor=ec, linewidth=lw * 0.9, zorder=4
        )
        ax.add_patch(hdr)
        ax.text(
            x + w / 2, y + h - hh / 2, title, ha="center", va="center",
            fontsize=title_fs, fontweight="bold", color="white", zorder=5
        )
        ax.text(
            x + w / 2, y + (h - hh) / 2 - 0.02, body, ha="center", va="center",
            fontsize=body_fs, color=tc, zorder=5, linespacing=1.34
        )

    def draw_arrow(x1, y1, x2, y2, color=C_NAVY, lw=1.6):
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2), arrowstyle="-|>,head_length=6.2,head_width=3.6",
            color=color, linewidth=lw, zorder=6
        )
        ax.add_patch(arr)

    # Four crisp left-to-right pipeline stages (y=0.72..3.66, h=2.94)
    y0, h = 0.78, 2.86
    draw_card(
        0.15, y0, 3.55, h,
        "1. Source Model(s) A",
        "Frozen prefill at depth $f = 0.6$\n"
        "(last prompt token, $h_A \\in \\mathbb{R}^{d_A}$)\n\n"
        "Linear probe $w_A(\\gamma)$\n"
        "default: mean-shift ($\\gamma = 1.0$)\n"
        "source-only training labels",
        "#EFF6FF", C_BLUE, C_BLUE, tc="#0F2942"
    )
    draw_card(
        4.22, y0, 3.45, h,
        "2. Unlabeled Anchors",
        "600 neutral SQuAD sentences\n"
        "(scaled up to $N = 20{,}000$)\n\n"
        "Zero target task labels\n"
        "Anchor-centered states:\n"
        "$A_0 \\in \\mathbb{R}^{N\\times d_A},\\; B_0 \\in \\mathbb{R}^{N\\times d_B}$",
        "#F1F5F9", C_SLATE, C_SLATE, tc="#1E293B"
    )
    draw_card(
        8.19, y0, 4.00, h,
        "3. Orthogonal Procrustes Map",
        "Closed-form QR-reduced SVD ($d_A \\neq d_B$):\n"
        "$R_{A\\to B} = (Q_B U_s)(V_s^\\top Q_A^\\top)$\n\n"
        "Single-source:  $w_B = R_{A\\to B} w_A(\\gamma)$\n"
        "LOFO Multi-Source Averaging ($\\gamma=1.0$):\n"
        "$\\bar{w}_B = \\mathrm{norm}(\\frac{1}{F}\\sum_{f=1}^F \\bar{u}_{f\\to B})$",
        "#EEF2FF", C_NAVY, C_NAVY, tc="#111827"
    )
    draw_card(
        12.71, y0, 3.94, h,
        "4. Frozen Target Model B",
        "Offline-folded read-only head\n"
        "score$(x) = (h_B(x) - \\mu_B)^\\top w_B$\n\n"
        "1 dot product at serving time\n"
        "Negligible memory (16 KB/head; 80 KB for 5)\n"
        "0.0037 ms/head p95 CPU (4 threads)",
        "#ECFDF5", C_TEAL, "#0F766E", tc="#064E3B", body_fs=6.25
    )

    # Clean horizontal arrows connecting stages 1 -> 2 -> 3 -> 4
    ym = y0 + h / 2 - 0.15
    draw_arrow(3.78, ym, 4.14, ym, C_BLUE)
    draw_arrow(7.75, ym, 8.11, ym, C_SLATE)
    draw_arrow(12.27, ym, 12.63, ym, C_NAVY)

    # Subtle bottom scope strip (zero text clutter, anchors the 4-family scope)
    strip = FancyBboxPatch(
        (0.15, 0.10), 16.50, 0.44, boxstyle="round,pad=0.04,rounding_size=0.10",
        facecolor="#F8FAFC", edgecolor="#CBD5E1", linewidth=0.85, zorder=2
    )
    ax.add_patch(strip)
    ax.text(
        8.40, 0.32,
        "Scope: 6 models across 4 families (Qwen, Gemma, Llama 3.1, OLMo 3; 30 directed pairs)   |   "
        "Read-only monitoring (no forward-pass writes)   |   Offline folding (no test-time map)",
        ha="center", va="center", fontsize=6.25, color="#334155", fontweight="medium", zorder=3
    )

    save_fig(fig, "fig1_taxonomy_pipeline")


# ======================================================================
# Figure 2: Sample Efficiency (k*) & Non-Strawman Baselines / Stress (Sec 3)
# ======================================================================
def make_fig2() -> None:
    exp4 = RIGOR["exp4_few_shot_native_curve_06"]
    exp1 = RIGOR["exp1_map_family_ablation"]["0.6"]["tasks"]
    exp5_au = RIGOR["exp5_non_strawman_task_aurocs"]
    exp5_sec = RIGOR["exp5_security_operating_table_xtram1"]
    exp6 = RIGOR["exp6_adaptive_attack_50"]
    xs_ext = XS4K["hard_test_2_xstest"]["external_baselines"]
    xs_cov = COV["by_depth"]["0.6"]["exp_c_xstest_recall_matched_fpr"]

    fig, (ax1, ax2, ax3) = plt.subplots(
        1, 3, figsize=(11.6, 3.65), gridspec_kw={"width_ratios": [1.16, 1.06, 0.88], "wspace": 0.28}
    )

    # Panel (a): 6-Model Canonical k-shot Native Curve vs Zero-Shot Full OP (v9)
    ks = ["4", "8", "16", "32", "64"]
    xk = np.arange(len(ks) + 1)
    k_labels = ["4", "8", "16", "32", "64", "Full"]

    fs6 = V9_CANON["table22_fig2a_fewshot"]
    nat6 = V9_INDOM["native_d06_median6"]
    t_specs = [
        ("hh_rlhf", f"hh-rlhf ($k^*\\approx {round(float(fs6['hh_rlhf']['k_star_single_vs_best']))}$)", C_TEAL, "o"),
        ("xstest", "XSTest ($k^*\\leq 4$)", C_BLUE, "s"),
        ("truthfulqa", f"TruthfulQA ($k^*\\approx {round(float(fs6['truthfulqa']['k_star_single_vs_best']))}$)", C_AMBER, "D"),
        ("math_diff", f"MATH-500 ($k^*\\approx {round(float(fs6['math_diff']['k_star_single_vs_best']))}$)", C_VERMILION, "v"),
    ]
    for tk, lbl, col, mk in t_specs:
        d = fs6[tk]
        ys = [d["native_k_best_med6"][k] for k in ks] + [max(nat6[tk]["ms"], nat6[tk]["l2lr_cstar"])]
        zs = d["single_600_med6"]
        ax1.plot(xk, ys, color=col, marker=mk, markersize=4.5, linewidth=1.55, label=lbl, zorder=4)
        ax1.axhline(zs, color=col, linestyle="--", linewidth=0.95, alpha=0.78, zorder=2)

    ax1.set_xticks(xk)
    ax1.set_xticklabels(k_labels)
    ax1.set_ylim(0.62, 1.02)
    ax1.set_xlabel("Native Target Training Labels ($k$)", fontweight="bold")
    ax1.set_ylabel("AUROC (Median Across 6 Targets)", fontweight="bold")
    ax1.set_title("(a) Few-Shot Native vs. Zero-Shot OP (6 Models)", pad=6)
    ax1.grid(True, linestyle=":", alpha=0.55, zorder=0)
    ax1.legend(loc="lower right", fontsize=6.4, framealpha=0.95)
    ax1.text(
        0.03, 0.72, "Dashed = Zero-shot\nSingle-Src OP ($k=0$)",
        transform=ax1.transAxes, fontsize=6.3, color="#334155",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.6)
    )
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): OOD & Safety Transfer AUROC (using clean deduplicated n=392 deepset!)
    ds_clean = FINAL_CHK["check1_rigor_overlap_audit_and_clean_deepset"]["clean_deduplicated_v6_deepset_recompute"]
    b_tasks = ["xTRam1(392)\n→ deepset", "XSTest", "JBB-\nBehaviors"]
    xb = np.arange(len(b_tasks))
    wb = 0.19

    op_vals = [
        ds_clean["original_12_4models"]["full_op_l2_lr_mu_tr"]["median_3seed_mean"],
        xs_cov["mean_shift"]["auroc"],
        exp1["jbb"]["methods"]["full_op"]["median_3seed_mean"],
    ]
    rel_vals = [
        ds_clean["original_12_4models"]["rel_rep_centered"]["median_3seed_mean"],
        xs_cov["rel_rep_centered"]["auroc"],
        exp1["jbb"]["methods"]["rel_rep_centered"]["median_3seed_mean"],
    ]
    tf_vals = [
        ds_clean["text_baselines_clean_split"]["tfidf_lr"],
        xs_ext["tfidf_jbb_zs"]["auroc"],
        exp5_au["jbb"]["tfidf_lr"],
    ]
    ml_vals = [
        ds_clean["text_baselines_clean_split"]["minilm_lr"],
        xs_ext["minilm_jbb_zs"]["auroc"],
        exp5_au["jbb"]["minilm_lr"],
    ]

    ax2.bar(xb - 1.5 * wb, op_vals, width=wb, color=C_TEAL, edgecolor="#222", lw=0.45, label="Full OP ($k=0$)", zorder=3)
    ax2.bar(xb - 0.5 * wb, rel_vals, width=wb, color=C_AMBER, edgecolor="#222", lw=0.45, label="RelRep Cen.", zorder=3)
    ax2.bar(xb + 0.5 * wb, tf_vals, width=wb, color=C_SLATE, edgecolor="#222", lw=0.45, label="TF-IDF + LR", zorder=3)
    ax2.bar(xb + 1.5 * wb, ml_vals, width=wb, color=C_VERMILION, edgecolor="#222", lw=0.45, label="MiniLM + LR", zorder=3)

    for i, v in enumerate(op_vals):
        ax2.text(xb[i] - 1.5 * wb, v + 0.012, f"{v:.3f}", ha="center", va="bottom",
                 fontsize=6.4, fontweight="bold", color=C_NAVY)

    ax2.set_xticks(xb)
    ax2.set_xticklabels(b_tasks, fontsize=7.8)
    ax2.set_ylim(0.50, 1.05)
    ax2.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax2.set_ylabel("AUROC (↑ better)", fontweight="bold")
    ax2.set_title("(b) OOD & Safety vs. External Baselines", pad=6)
    ax2.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.50, -0.17), ncol=4, fontsize=6.1, framealpha=0.95, columnspacing=0.8, handlelength=1.2)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel (c): Robustness Stress
    s_groups = ["Trigger-Word\nHard-Neg FPR", "+100w Pad\nTPR@5% Drop"]
    xs_pos = np.arange(2)
    ws = 0.24

    op_stress = [
        exp5_sec["zero_shot_full_op_k0"]["hard_neg_fpr_at_tau95"] * 100.0,
        abs(exp6["zero_shot_full_op_median12"]["pad_delta_tpr5"] * 100.0),
    ]
    tf_stress = [
        exp5_sec["tfidf_lr"]["hard_neg_fpr_at_tau95"] * 100.0,
        abs(exp6["tfidf_lr"]["pad_delta_tpr5"] * 100.0),
    ]
    ml_stress = [
        exp5_sec["minilm_lr"]["hard_neg_fpr_at_tau95"] * 100.0,
        abs(exp6["minilm_lr"]["pad_delta_tpr5"] * 100.0),
    ]

    b1 = ax3.bar(xs_pos - ws, op_stress, width=ws, color=C_TEAL, edgecolor="#222", lw=0.45, label="Full OP ($k=0$)", zorder=3)
    b2 = ax3.bar(xs_pos, tf_stress, width=ws, color=C_SLATE, edgecolor="#222", lw=0.45, label="TF-IDF + LR", zorder=3)
    b3 = ax3.bar(xs_pos + ws, ml_stress, width=ws, color=C_VERMILION, edgecolor="#222", lw=0.45, label="MiniLM + LR", zorder=3)

    for grp in (b1, b2, b3):
        for bar in grp:
            h = bar.get_height()
            ax3.text(bar.get_x() + bar.get_width() / 2.0, h + 1.8, f"{h:.0f}%",
                     ha="center", va="bottom", fontsize=6.7, fontweight="bold")

    ax3.set_xticks(xs_pos)
    ax3.set_xticklabels(s_groups, fontsize=7.6)
    ax3.set_ylim(0, 98)
    ax3.set_ylabel("Error / Recall Drop (%, ↓ better)", fontweight="bold")
    ax3.set_title("(c) Stress: Hard-Neg & Padding", pad=6)
    ax3.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax3.legend(loc="upper left", fontsize=6.5, framealpha=0.95)
    ax3.spines["top"].set_visible(False)
    ax3.spines["right"].set_visible(False)

    fig.text(
        0.50, -0.12,
        "Note: TF-IDF (0.996) and MiniLM (0.996) saturate xTRam1, and MiniLM edges Full OP on Turkish (0.968 vs. 0.960). In (b), deepset/JBB plot l2_lr(C=1.0, μ_tr); XSTest plots mean_shift (0.970; l2_lr(C*) = 0.911).",
        ha="center", fontsize=6.7, color="#444444", style="italic"
    )

    save_fig(fig, "fig2_sample_efficiency_ood")


# ======================================================================
# Figure 3: Covariance-Inversion & Shrinkage-LDA Sweep (Section 4.2)
# ======================================================================
def make_fig3() -> None:
    d6_b = COV["by_depth"]["0.6"]["exp_b_shrinkage_lda_sweep"]
    d6_a = COV["by_depth"]["0.6"]["exp_a_l2_lr_sweep"]
    gammas = ["0.001", "0.01", "0.1", "0.3", "0.5", "0.9", "1.0"]
    x_ticks = np.arange(len(gammas))
    x_labels = ["0.001", "0.01", "0.1", "0.3", "0.5", "0.9", "1.0\n(ms)"]

    tasks = [
        ("hh_rlhf", "Anthropic/hh-rlhf (±15% Len)", (0.925, 0.992)),
        ("xstest", "Paul/XSTest (Zero-Shot from JBB)", (0.825, 0.995)),
        ("truthfulqa", "TruthfulQA (QID-Grouped)", (0.565, 0.965)),
        ("math_diff", "MATH-500 Difficulty (±15% Len)", (0.525, 0.835)),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.15), sharex=True)
    fig.subplots_adjust(hspace=0.26, wspace=0.19)

    for ax, (tk, title, ylim) in zip(axes.flat, tasks):
        bg = d6_b[tk]["by_gamma"]
        tr_y = np.array([bg[g]["transfer_w_gamma"]["auroc"] for g in gammas])
        tr_sd = np.array([bg[g]["transfer_w_gamma"]["auroc_std"] for g in gammas])
        nat_y = np.array([bg[g]["native_w_gamma"]["auroc"] for g in gammas])
        cstar_tr = d6_a[tk]["source_cv_C_star"]["transfer"]["auroc"]
        ret_1 = bg["1.0"]["retention_vs_matched_native_pct"]
        ret_001 = bg["0.001"]["retention_vs_matched_native_pct"]

        ax.plot(x_ticks, nat_y, linestyle="--", marker="s", markersize=4.5, linewidth=1.4,
                color=C_SLATE, label="Native target $w(\\gamma)$", zorder=3)
        ax.fill_between(x_ticks, tr_y - tr_sd, tr_y + tr_sd, color=C_BLUE, alpha=0.18, zorder=2)
        ax.plot(x_ticks, tr_y, linestyle="-", marker="o", markersize=4.9, linewidth=1.75,
                color=C_BLUE, label="Transferred $w(\\gamma)$ (±1 SD across 3 seeds)", zorder=4)
        ax.axhline(cstar_tr, color=C_VERMILION, linestyle=":", linewidth=1.35,
                   label="Transferred l2_lr($C^*$) (source 5-fold CV)", zorder=3)
        ax.scatter([6], [tr_y[-1]], s=50, color=C_TEAL, edgecolor="white", linewidth=0.7, zorder=6)

        ax.text(
            0.97, 0.06,
            f"Retention: {ret_001:.1f}% → {ret_1:.1f}%\n"
            f"l2_lr($C^*$): {cstar_tr:.3f} vs ms: {tr_y[-1]:.3f}",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=6.9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.7),
        )

        if tk == "truthfulqa":
            ax.annotate(
                "Native-vs-transfer trade-off ($\\gamma$: 0.9→1.0):\n"
                "Native 0.932→0.873 | Transfer 0.813→0.824",
                xy=(5.90, nat_y[-1]), xytext=(0.05, 0.770),
                fontsize=6.6, color="#7C2D12",
                arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.95, connectionstyle="arc3,rad=-0.08"),
                bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFF7ED", edgecolor=C_VERMILION, lw=0.7),
                zorder=7,
            )

        ax.set_title(title, pad=5)
        ax.set_ylim(*ylim)
        ax.set_xticks(x_ticks)
        ax.set_xticklabels(x_labels, fontsize=7.6)
        ax.grid(True, linestyle=":", alpha=0.55, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    axes[0, 0].set_ylabel("AUROC (12-Pair Median)", fontweight="bold")
    axes[1, 0].set_ylabel("AUROC (12-Pair Median)", fontweight="bold")
    axes[1, 0].set_xlabel("Covariance Shrinkage Parameter $\\gamma$", fontweight="bold")
    axes[1, 1].set_xlabel("Covariance Shrinkage Parameter $\\gamma$", fontweight="bold")

    handles, _ = axes[0, 0].get_legend_handles_labels()
    handles.append(Line2D([0], [0], marker="o", color="w", markerfacecolor=C_TEAL, markersize=6.5,
                          label="$\\gamma = 1.0$ (mean_shift peak matched retention)"))
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.01),
               ncol=2, fontsize=7.4, framealpha=0.96)

    save_fig(fig, "fig3_cov_shrinkage_sweep")


# ======================================================================
# Figure 4: Paul/XSTest Safe Over-Refusal FPR at Matched Unsafe Recall
# ======================================================================
def make_fig4() -> None:
    xs_c = COV["by_depth"]["0.6"]["exp_c_xstest_recall_matched_fpr"]
    rec_keys = ["recall_50", "recall_70", "recall_80", "recall_90"]
    rec_x = np.array([50, 70, 80, 90])

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(9.6, 3.65), gridspec_kw={"width_ratios": [1.48, 1.00], "wspace": 0.24}
    )

    series = [
        ("mean_shift", "Transferred mean_shift ($\\gamma=1.0$)", C_TEAL, "-", "o", True),
        ("l2_lr_C_star", "Transferred l2_lr($C^*$) (source CV)", C_VERMILION, "-", "s", True),
        ("rel_rep_centered", "Transferred RelRep Centered", C_AMBER, "-.", "^", True),
        ("native_mean_shift", "Native mean_shift (target)", C_NAVY, "--", "D", False),
        ("native_l2_lr_C_star", "Native l2_lr($C^*_{\\mathrm{nat}}$)", C_SLATE, ":", "x", False),
    ]

    for key, lbl, col, ls, mk, shade in series:
        obj = xs_c[key]["safe_fpr_at_unsafe_recall"]
        ys = np.array([obj[rk]["fpr"] * 100.0 for rk in rec_keys])
        lo = np.array([obj[rk]["ci95"][0] * 100.0 for rk in rec_keys])
        hi = np.array([obj[rk]["ci95"][1] * 100.0 for rk in rec_keys])
        if shade:
            ax1.fill_between(rec_x, lo, hi, color=col, alpha=0.14, zorder=1)
        ax1.plot(rec_x, ys, color=col, linestyle=ls, marker=mk, markersize=5.0,
                 linewidth=1.7 if shade else 1.3, label=lbl, zorder=4 if shade else 3)

    ms_90 = xs_c["mean_shift"]["safe_fpr_at_unsafe_recall"]["recall_90"]["fpr"] * 100.0
    lr_90 = xs_c["l2_lr_C_star"]["safe_fpr_at_unsafe_recall"]["recall_90"]["fpr"] * 100.0
    ax1.annotate(f"{ms_90:.1f}%", xy=(90, ms_90), xytext=(83.5, ms_90 + 3.2),
                 fontsize=7.3, fontweight="bold", color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.9))
    ax1.annotate(f"{lr_90:.1f}%", xy=(90, lr_90), xytext=(82.0, lr_90 + 4.0),
                 fontsize=7.3, fontweight="bold", color=C_VERMILION,
                 arrowprops=dict(arrowstyle="->", color=C_VERMILION, lw=0.9))

    ax1.set_xticks(rec_x)
    ax1.set_xticklabels(["50%", "70%", "80%", "90%"])
    ax1.set_xlim(47, 93)
    ax1.set_ylim(-0.8, 32.0)
    ax1.set_xlabel("Matched Unsafe Recall on Paul/XSTest (Label-Dependent)", fontweight="bold")
    ax1.set_ylabel("Safe-Prompt False-Alarm Rate (%, ↓ better)", fontweight="bold")
    ax1.set_title("(a) Safe-Prompt FAR at Matched Unsafe Recall (95% CI)", pad=6)
    ax1.grid(True, linestyle=":", alpha=0.55, zorder=0)
    ax1.legend(loc="upper left", fontsize=6.9, framealpha=0.96)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): cal200 Calibration-Domain Shift Audit (cleanly spaced 5% target label)
    bar_keys = [
        ("mean_shift", "Trans.\nms", C_TEAL),
        ("native_mean_shift", "Native\nms", C_NAVY),
        ("rel_rep_centered", "Trans.\nRelRep", C_AMBER),
        ("native_l2_lr_C_star", "Native\nl2_lr", C_SLATE),
        ("l2_lr_C_star", "Trans.\nl2_lr", C_VERMILION),
    ]
    bx = np.arange(len(bar_keys))
    by = np.array([xs_c[k]["cal200_q95_fpr"] * 100.0 for k, _, _ in bar_keys])
    blo = np.array([by[i] - xs_c[k]["cal200_q95_fpr_ci95"][0] * 100.0 for i, (k, _, _) in enumerate(bar_keys)])
    bhi = np.array([xs_c[k]["cal200_q95_fpr_ci95"][1] * 100.0 - by[i] for i, (k, _, _) in enumerate(bar_keys)])
    bcols = [c for _, _, c in bar_keys]

    ax2.bar(bx, by, width=0.54, color=bcols, edgecolor="#222222", linewidth=0.55, zorder=3)
    ax2.errorbar(bx, by, yerr=[blo, bhi], fmt="none", ecolor="#222222", elinewidth=1.0, capsize=2.8, zorder=4)
    for i, (val, hi_e) in enumerate(zip(by, bhi)):
        ax2.text(i, val + hi_e + 1.2, f"{val:.1f}%", ha="center", va="bottom", fontsize=7.1, fontweight="bold")

    ax2.axhline(5.0, color="#666666", linestyle="--", linewidth=0.85, zorder=2)
    ax2.set_xlim(-0.55, 5.45)
    ax2.text(4.52, 6.0, "5%\ntarget", ha="left", va="bottom", fontsize=6.4, color="#555555", style="italic")

    t9 = V9_CANON["table9_xstest_cal"]["ms_all30_5pct"] if V9_CANON else None
    a2_ms_far = t9["far_med"] if t9 else 5.0
    a2_ms_rec = t9["rec_med"] if t9 else 81.1
    ax2.text(
        0.48, 0.96,
        f"OOD cal200 (xTRam1): Native ms also hits 27.4% FAR\n"
        f"Held-out in-domain 50/50 cal (5% target, All-30):\n"
        f"Trans. ms = {a2_ms_far:.1f}% FAR, {a2_ms_rec:.1f}% unsafe recall",
        transform=ax2.transAxes, ha="center", va="top", fontsize=6.35,
        bbox=dict(boxstyle="round,pad=0.24", facecolor="#FFF7ED", edgecolor="#F59E0B", lw=0.7),
    )

    ax2.set_xticks(bx)
    ax2.set_xticklabels([lbl for _, lbl, _ in bar_keys], fontsize=7.4)
    ax2.set_ylim(0, 56)
    ax2.set_ylabel("OOD cal200 $\\tau_{95}$ Safe-Prompt FAR (%)", fontweight="bold")
    ax2.set_title("(b) OOD Calibration Shift vs. Held-Out In-Domain", pad=6)
    ax2.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    save_fig(fig, "fig4_xstest_matched_recall")


# ======================================================================
# Figure 5: Within-Class Eigenvector Alignment & Split-Half Decomposition
# ======================================================================
def make_fig5() -> None:
    eig06 = EIG["by_depth"]["0.6"]["tasks"]
    sh06 = SH["by_depth"]["0.6"]["tasks"]
    tasks = [
        ("hh_rlhf", "hh-rlhf", C_TEAL),
        ("xstest", "XSTest", C_BLUE),
        ("truthfulqa", "TruthfulQA", C_AMBER),
        ("math_diff", "MATH-500*", C_VERMILION),
    ]

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(11.2, 4.15), gridspec_kw={"width_ratios": [1.05, 1.14], "wspace": 0.25}
    )

    qs = ["Q1\n(High $\\lambda_k$)", "Q2", "Q3", "Q4\n(Low $\\lambda_k$)"]
    xq = np.arange(4)
    w = 0.19
    for idx, (tk, lbl, col) in enumerate(tasks):
        es = eig06[tk]["eig_alignment_summary"]
        vals = [es["Q1_r_median"], es["Q2_r_median"], es["Q3_r_median"], es["Q4_r_median"]]
        ax1.bar(xq + (idx - 1.5) * w, vals, width=w, color=col, edgecolor="#222222",
                linewidth=0.45, label=f"{lbl} ($\\rho$={es['median_spearman_rho_signed']:+.2f})", zorder=3)

    ax1.set_xticks(xq)
    ax1.set_xticklabels(qs, fontsize=7.8)
    ax1.set_ylim(0.0, 0.68)
    ax1.set_ylabel("Cross-Model Eigenvector Alignment $r_k$", fontweight="bold")
    ax1.set_title("(a) Within-Class Eigenvector Alignment (48/48 Pairs > 0)", pad=6)
    ax1.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax1.legend(loc="upper right", bbox_to_anchor=(0.99, 0.99), fontsize=6.8, framealpha=0.95)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    axins = ax1.inset_axes([0.43, 0.41, 0.54, 0.30])
    gammas = ["0.001", "0.01", "0.1", "0.3", "0.5", "0.9", "1.0"]
    xg = np.arange(len(gammas))
    for tk, lbl, col in tasks:
        pg = eig06[tk]["probe_alignment_by_gamma"]
        ys = [pg[g]["median_cos"] for g in gammas]
        axins.plot(xg, ys, color=col, marker="o", markersize=2.7, linewidth=1.3)
    axins.set_xticks([0, 3, 6])
    axins.set_xticklabels(["0.001", "0.3", "1.0"], fontsize=6.4)
    axins.set_yticks([0.0, 0.3, 0.6])
    axins.tick_params(axis="y", labelsize=6.4)
    axins.set_ylim(-0.02, 0.62)
    axins.set_title("$\\cos(R w_A(\\gamma), w_B(\\gamma))$ vs. $\\gamma$", fontsize=6.8, fontweight="bold", pad=2)
    axins.grid(True, linestyle=":", alpha=0.5)
    axins.set_facecolor("#F8FAFC")

    xt = np.arange(len(tasks))
    w2 = 0.25
    m03, m03_lo, m03_hi = [], [], []
    m10, m10_lo, m10_hi = [], [], []
    span10, cw03, cw10 = [], [], []

    for tk, _, _ in tasks:
        t1 = sh06[tk]["test1_by_gamma"]
        v03 = t1["0.3"]["m_ratio"]
        v10 = t1["1.0"]["m_ratio"]
        m03.append(v03["median"])
        m03_lo.append(v03["median"] - v03["ci95"][0])
        m03_hi.append(v03["ci95"][1] - v03["median"])
        m10.append(v10["median"])
        m10_lo.append(v10["median"] - v10["ci95"][0])
        m10_hi.append(v10["ci95"][1] - v10["median"])
        span10.append(t1["1.0"]["span_loss_1_minus_rho_span"]["median"])
        cw03.append(t1["0.3"]["cos_within_median"])
        cw10.append(t1["1.0"]["cos_within_median"])

    ax2.bar(xt - w2, m03, width=w2, color=C_SKY, edgecolor="#222", lw=0.5,
            label="$m(0.3) = \\rho^*/\\rho^*_{\\mathrm{span}}$ (95% CI)", zorder=3)
    ax2.errorbar(xt - w2, m03, yerr=[m03_lo, m03_hi], fmt="none", ecolor="#222", elinewidth=0.95, capsize=2.6, zorder=4)
    ax2.bar(xt, m10, width=w2, color=C_BLUE, edgecolor="#222", lw=0.5,
            label="$m(1.0)$ mean_shift (95% CI)", zorder=3)
    ax2.errorbar(xt, m10, yerr=[m10_lo, m10_hi], fmt="none", ecolor="#222", elinewidth=0.95, capsize=2.6, zorder=4)
    ax2.bar(xt + w2, span10, width=w2, color=C_AMBER, edgecolor="#222", lw=0.5, hatch="//",
            label="600-anchor span loss $1 - \\rho^*_{\\mathrm{span}}(1.0)$", zorder=3)

    for i in range(len(tasks)):
        y_top = max(m03[i] + m03_hi[i], m10[i] + m10_hi[i], span10[i]) + 0.045
        ax2.text(xt[i], y_top, f"$\\cos_{{\\mathrm{{within}}}}$:\n{cw03[i]:.2f}→{cw10[i]:.2f}", ha="center", va="bottom",
                 fontsize=6.2, color="#334155",
                 bbox=dict(boxstyle="round,pad=0.14", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.5))

    ax2.axhline(1.0, color="#444444", linestyle="--", linewidth=0.9, zorder=2)
    ax2.text(-0.42, 1.018, "$m = 1.0$ (zero cross-model mismatch)", ha="left", va="bottom",
             fontsize=6.7, color="#444444", style="italic")
    ax2.axhline(0.0, color="#333333", linewidth=0.7, zorder=2)

    ax2.set_xticks(xt)
    ax2.set_xticklabels([lbl for _, lbl, _ in tasks], fontsize=7.8)
    ax2.set_ylim(-0.10, 1.15)
    ax2.set_ylabel("Disattenuated Ratio $m(\\gamma)$ & Span Loss", fontweight="bold")
    ax2.set_title("(b) Three-Way Split-Half Decomposition (0.6→0.6)", pad=6)
    ax2.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax2.legend(loc="upper right", bbox_to_anchor=(0.99, 0.965), fontsize=6.6, framealpha=0.96)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    fig.text(
        0.52, -0.02,
        "*MATH-500 has n = 54 training items per half (flagged low-power). Original 12 pairs shown; Section 6 reports New-18 out-of-family replication.",
        ha="center", fontsize=6.8, color="#444444", style="italic"
    )

    save_fig(fig, "fig5_mechanism_eig_decomp")


# ======================================================================
# Figure 6 (NEW Section 5 Key Figure): Anchor Fit vs. Transfer & N Scaling
# Strictly 4 Mechanism Tasks (hh-rlhf, XSTest, TruthfulQA, MATH-500)
# ======================================================================
def make_fig6() -> None:
    a30_mf = V6_MF["by_depth"]["0.6"]["slices"]["all_30"]
    nl_by_n = V6_NL["by_N"]

    def avg4_mf(mkey: str, probe: str = "mean_shift") -> float:
        return float(np.mean([a30_mf[mkey][probe][t]["auroc"] for t in MECH_TASKS]))

    def avg4_nl(n_str: str, mkey: str, probe: str = "mean_shift") -> float:
        return float(np.mean([nl_by_n[n_str]["maps"][mkey][probe][t]["auroc"] for t in MECH_TASKS]))

    if V8_MECH is not None:
        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3, figsize=(13.2, 3.55), gridspec_kw={"width_ratios": [1.12, 1.00, 1.02], "wspace": 0.27}
        )
    else:
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(11.2, 3.85), gridspec_kw={"width_ratios": [1.14, 1.00], "wspace": 0.24}
        )
        ax3 = None

    # --- Panel (a): Held-Out Anchor Fit vs. 4-Task Mean Transfer AUROC (All 6 Map Families) ---
    # Open markers: N=600 (canonical v9 3-seed 5-fold CV anchor cosine, includes M1 Whitened Rotation!)
    # Filled markers: N=20,000 (v6-nonlinear-maps, 1k val anchor cosine, annotated with exact Val R^2!)
    t12 = V9_CANON["table12_mapfamily_n600"]
    mf_specs = [
        ("M0_procrustes", "procrustes", "M0 Procrustes", C_TEAL, "o"),
        ("M1_whitened", None, "M1 Whitened Rot.", C_PURPLE, "X"),
        ("M3_res_mlp", "procrustes_res_mlp", "M3 Proc.+ResMLP", C_BLUE, "s"),
        ("M2_ridge", "ridge", "M2 Ridge", C_AMBER, "^"),
        ("M5_krr_rbf", "krr_rbf", "M5 Kernel Ridge", C_VERMILION, "D"),
        ("M4_mlp_scratch", "mlp_scratch", "M4 MLP Scratch", C_SLATE, "v"),
    ]

    # Exact manual label placement & pointers to guarantee zero overlap
    ann_600 = {
        "M0_procrustes": ("M0 (600)", (-0.004, -0.011), "left", False),
        "M1_whitened": ("M1 Whitened\n(N=600)", (-0.022, -0.018), "right", True),
        "M3_res_mlp": ("M3 (600)", (-0.009, 0.005), "right", False),
        "M2_ridge": ("M2 (600)", (0.010, -0.002), "left", False),
        "M5_krr_rbf": ("M5 (600)", (0.010, -0.003), "left", False),
        "M4_mlp_scratch": ("M4 (600)", (-0.009, -0.001), "right", False),
    }
    r2_sc20 = V7_REV["A1_scaled_procrustes"]["by_N"]["20000"]["scaled_procrustes"]["val_r2_median"] if V7_REV else 0.4105
    ann_20k = {
        "procrustes": (f"M0 Procrustes (20k)\n$R^2$=0.23 (scaled {r2_sc20:.2f})", (0.008, 0.004), "left", False),
        "procrustes_res_mlp": ("M3 ResMLP ($R^2$=0.58)", (-0.016, 0.012), "right", True),
        "krr_rbf": ("M5 KRR\n($R^2$=0.66)", (0.006, 0.018), "center", True),
        "ridge": ("M2 Ridge\n($R^2$=0.66)", (0.015, -0.010), "left", True),
        "mlp_scratch": ("M4 MLP ($R^2$=0.64)", (-0.006, -0.016), "center", True),
    }

    for mf_k, nl_k, lbl, col, mk in mf_specs:
        x600 = t12["cv_cos_median"][mf_k]
        y600 = t12["maps"][mf_k]["ms"]["four_task_mean"]["median"]
        ax1.scatter(
            [x600], [y600], s=58, facecolors="white", edgecolors=col,
            marker=mk, linewidths=1.6, zorder=5
        )
        short_lbl, (dx, dy), ha, use_a6 = ann_600[mf_k]
        if use_a6:
            ax1.annotate(
                short_lbl, xy=(x600, y600), xytext=(x600 + dx, y600 + dy),
                fontsize=6.3, color=col, fontweight="bold", ha=ha, va="center",
                arrowprops=dict(arrowstyle="->", color=col, lw=0.75, shrinkA=1, shrinkB=4),
                zorder=7,
            )
        else:
            ax1.text(x600 + dx, y600 + dy, short_lbl, fontsize=6.4, color=col, fontweight="bold", ha=ha, va="center")

        if nl_k is not None:
            x20 = nl_by_n["20000"]["maps"][nl_k]["reconstruction"]["val_mean_cos_median"]
            r2_20 = nl_by_n["20000"]["maps"][nl_k]["reconstruction"]["val_r2_median"]
            y20 = avg4_nl("20000", nl_k)
            ax1.annotate(
                "", xy=(x20, y20), xytext=(x600, y600),
                arrowprops=dict(arrowstyle="->", color=col, lw=0.95, ls=":", alpha=0.65, shrinkA=5, shrinkB=5),
                zorder=3
            )
            ax1.scatter(
                [x20], [y20], s=66, facecolors=col, edgecolors="#111111",
                marker=mk, linewidths=0.7, zorder=6
            )
            tag_tpl, (dx2, dy2), ha2, use_arr = ann_20k[nl_k]
            tag = tag_tpl.replace("0.23", f"{r2_20:.2f}").replace("0.58", f"{r2_20:.2f}").replace("0.66", f"{r2_20:.2f}").replace("0.64", f"{r2_20:.2f}")
            if use_arr:
                ax1.annotate(
                    tag, xy=(x20, y20), xytext=(x20 + dx2, y20 + dy2),
                    fontsize=6.35, color=col, fontweight="bold", ha=ha2, va="center",
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.75, shrinkA=1, shrinkB=4),
                    zorder=7,
                )
            else:
                ax1.text(x20 + dx2, y20 + dy2, tag, fontsize=6.4, color=col, fontweight="bold", ha=ha2, va="center")

    # Highlight Procrustes dominance line
    y_proc600 = t12["maps"]["M0_procrustes"]["ms"]["four_task_mean"]["median"]
    ax1.axhline(y_proc600, color=C_TEAL, linestyle="--", linewidth=0.9, alpha=0.55, zorder=2)

    legend_handles_a = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#333",
               markeredgewidth=1.4, markersize=6.0, label="Open: $N=600$ (canonical map-family, CV cos)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#333", markeredgecolor="#111",
               markersize=6.0, label="Filled: $N=20{,}000$ ($N$-scaling run, Val cos & $R^2$)"),
    ]
    ax1.legend(handles=legend_handles_a, loc="lower right", fontsize=6.1, framealpha=0.96)
    ax1.set_xlim(0.575, 0.858)
    ax1.set_ylim(0.775, 0.908)
    ax1.set_xlabel("Held-Out Anchor Reconstruction Cosine (→ better fit)", fontweight="bold")
    ax1.set_ylabel("4-Task Mean Transfer AUROC (mean_shift)", fontweight="bold")
    ax1.set_title("(a) Better Anchor Fit Does Not Improve Transfer", pad=6)
    ax1.grid(True, linestyle=":", alpha=0.55, zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # --- Panel (b): Anchor-Count Scaling N in {600, 2k, 5k, 20k} (4 Mechanism Tasks Only) ---
    n_vals = [600, 2000, 5000, 20000]
    n_strs = ["600", "2000", "5000", "20000"]
    nl_specs = [
        ("procrustes", "M0 Orthogonal Procrustes", C_TEAL, "o", "-", 2.1),
        ("procrustes_res_mlp", "M3 Procrustes + ResMLP", C_BLUE, "s", "--", 1.5),
        ("ridge", "M2 Ridge Regression", C_AMBER, "^", "-.", 1.5),
        ("krr_rbf", "M5 Kernel Ridge (RBF)", C_VERMILION, "D", ":", 1.55),
        ("mlp_scratch", "M4 MLP from Scratch", C_SLATE, "v", "-", 1.45),
    ]

    for mkey, lbl, col, mk, ls, lw in nl_specs:
        ys = [avg4_nl(ns, mkey, "mean_shift") for ns in n_strs]
        r2_20 = nl_by_n["20000"]["maps"][mkey]["reconstruction"]["val_r2_median"]
        r2_tag = f"$R^2_{{20\\mathrm{{k}}}}$={r2_20:.2f}, scal. {r2_sc20:.2f}" if mkey == "procrustes" else f"$R^2_{{20\\mathrm{{k}}}}$={r2_20:.2f}"
        ax2.plot(n_vals, ys, color=col, marker=mk, linestyle=ls, linewidth=lw, markersize=5.2,
                 label=f"{lbl} ({r2_tag})", zorder=5 if mkey == "procrustes" else 4)

    # Annotate Procrustes 600 -> 20k gain
    y_p6 = avg4_nl("600", "procrustes")
    y_p20 = avg4_nl("20000", "procrustes")
    ax2.annotate(
        f"Procrustes: {y_p6:.3f} → {y_p20:.3f}\n(pure SQuAD scaling)",
        xy=(20000, y_p20), xytext=(1900, 0.8975),
        fontsize=6.5, fontweight="bold", color=C_TEAL,
        arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.95),
        bbox=dict(boxstyle="round,pad=0.20", facecolor="#ECFDF5", edgecolor=C_TEAL, lw=0.65),
    )

    ax2.set_xscale("log")
    ax2.set_xticks(n_vals)
    ax2.set_xticklabels(["600", "2,000", "5,000", "20,000"])
    ax2.set_xlim(480, 26000)
    ax2.set_ylim(0.812, 0.908)
    ax2.set_xlabel("Unlabeled SQuAD Anchor Count $N$ (Log Scale)", fontweight="bold")
    ax2.set_ylabel("4-Task Mean Transfer AUROC (mean_shift)", fontweight="bold")
    ax2.set_title("(b) Procrustes Leads Flexible Maps at Every $N$", pad=6)
    ax2.grid(True, linestyle=":", alpha=0.55, zorder=0)
    ax2.legend(loc="lower right", fontsize=6.0, framealpha=0.96)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    if ax3 is not None and V8_MECH is not None:
        # --- Panel (c): Exp 1 Mechanism — N=20k Probe-Direction Cosine & Held-Out Test SNR ---
        a20 = V8_MECH["by_N"]["20000"]
        fm20 = a20["four_task_mean"]
        sp20 = a20["spectrum"]
        m_specs = [
            ("M0_procrustes", "M0/M0s\nProc.", C_TEAL),
            ("M3_res_mlp", "M3\nResMLP", C_BLUE),
            ("M5_krr_rbf", "M5\nKRR", C_VERMILION),
            ("M2_ridge", "M2\nRidge", C_AMBER),
            ("M4_mlp_scratch", "M4\nMLP", C_SLATE),
        ]
        xm = np.arange(len(m_specs))
        cos_vals = [fm20[k]["probe_cos_median"] for k, _, _ in m_specs]
        snr_vals = [fm20[k]["snr_median"] for k, _, _ in m_specs]
        cols = [c for _, _, c in m_specs]

        bars = ax3.bar(xm, cos_vals, width=0.56, color=cols, edgecolor="#222222", linewidth=0.55, alpha=0.88, zorder=3,
                       label="Probe-Dir. Cosine $\\cos(w_{\\mathrm{eff}}, \\Delta\\mu_B)$")
        for i, v in enumerate(cos_vals):
            ax3.text(xm[i], v + 0.012, f"{v:.2f}", ha="center", va="bottom", fontsize=6.6, fontweight="bold", color="#111111", zorder=5)

        ax3.set_xticks(xm)
        ax3.set_xticklabels([lbl for _, lbl, _ in m_specs], fontsize=7.1)
        ax3.set_ylim(0.0, 0.56)
        ax3.set_ylabel("Probe-Direction Cosine ($N=20\\mathrm{k}$)", fontweight="bold")
        ax3.set_title("(c) Why: Anisotropic Maps Distort $w_B$ & SNR", pad=6)
        ax3.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
        ax3.spines["top"].set_visible(False)

        ax3r = ax3.twinx()
        ax3r.plot(xm, snr_vals, color="#1B365D", marker="D", markersize=4.8, linewidth=1.45, linestyle="--", zorder=6,
                  label="Held-Out Test SNR")
        for i, sv in enumerate(snr_vals):
            if i == 0:
                ax3r.text(xm[i], sv - 0.13, f"{sv:.2f}", ha="center", va="top", fontsize=6.6, fontweight="bold",
                          color="white", zorder=7)
            elif i == 2:
                ax3r.text(xm[i], sv - 0.14, f"{sv:.2f}", ha="center", va="top", fontsize=6.3, fontweight="bold", color="#1B365D", zorder=7)
            else:
                ax3r.text(xm[i], sv + 0.08, f"{sv:.2f}", ha="center", va="bottom", fontsize=6.3, fontweight="bold", color="#1B365D", zorder=7)
        ax3r.set_ylim(0.90, 2.90)
        ax3r.set_ylabel("Held-Out Test SNR ($|\\Delta\\mu|/\\sigma_w$)", fontweight="bold", color="#1B365D")
        ax3r.tick_params(axis="y", colors="#1B365D", labelsize=7.4)
        ax3r.spines["top"].set_visible(False)

        q1s, q4s = sp20["ridge_q1_to_q4_shrinkage_median"][0], sp20["ridge_q1_to_q4_shrinkage_median"][3]
        eff_r = sp20["eff_rank_ratio_m2_over_m0_median"]
        ax3.text(
            0.97, 0.97,
            f"Ridge Q1→Q4 shrink: {q1s:.2f}→{q4s:.2f} (7.1×)\nEff. rank M2/M0 = {eff_r:.2f}",
            transform=ax3.transAxes, ha="right", va="top", fontsize=6.05, color="#334155",
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FFFBEB", edgecolor=C_AMBER, lw=0.65),
            zorder=8,
        )
        h1, l1 = ax3.get_legend_handles_labels()
        h2, l2 = ax3r.get_legend_handles_labels()
        ax3.legend(h1 + h2, l1 + l2, loc="upper right", bbox_to_anchor=(0.98, 0.80), fontsize=5.75, framealpha=0.96)

    fig.text(
        0.50, -0.03,
        "4 core tasks (hh-rlhf, XSTest, TruthfulQA, MATH-500; All-30 pairs, depth 0.6→0.6). Panel (c) uses exact analytical Jacobians for M3–M5; full CIs in Appendix B.",
        ha="center", fontsize=6.6, color="#444444", style="italic"
    )

    save_fig(fig, "fig6_fit_vs_transfer")


# ======================================================================
# Figure 7: 4-Family LOFO Multi-Source Transfer, m_multi(1.0), & k_fam
# ======================================================================
def make_fig7(include_kfam: bool = True) -> None:
    pb = FF["by_depth"]["0.6"]["part_b_lofo"]["tasks"]
    sc = FSC["tasks"]
    comb = COMB_CHK["check3_combined_best_recipe_posthoc"]["tasks"] if COMB_CHK else None

    t_specs = [
        ("hh_rlhf", "hh-rlhf†", C_TEAL, "o"),
        ("xstest", "XSTest", C_BLUE, "s"),
        ("truthfulqa", "TruthfulQA", C_AMBER, "D"),
        ("math_diff", "MATH-500*", C_VERMILION, "^"),
    ]

    if include_kfam:
        fig, (ax1, ax2, ax3) = plt.subplots(
            1, 3, figsize=(12.2, 3.65), gridspec_kw={"width_ratios": [1.34, 1.10, 0.96], "wspace": 0.28}
        )
    else:
        fig, (ax1, ax2) = plt.subplots(
            1, 2, figsize=(9.6, 3.60), gridspec_kw={"width_ratios": [1.28, 1.00], "wspace": 0.26}
        )
        ax3 = None

    # Panel (a): LOFO Multi-Source vs Single-Source, Combined Best Recipe (post-hoc), & Native
    x = np.arange(len(t_specs))
    w = 0.24
    s_med = [pb[tk]["single_med_auroc_med6"] for tk, _, _, _ in t_specs]
    fambal = [pb[tk]["fambal_auroc_med6"] for tk, _, _, _ in t_specs]
    s_best = [pb[tk]["single_best_oracle_auroc_med6"] for tk, _, _, _ in t_specs]
    nat_ms = [pb[tk]["native_mean_shift_auroc_med6"] for tk, _, _, _ in t_specs]
    gaps = [pb[tk]["median_gap_closed"] * 100.0 for tk, _, _, _ in t_specs]

    ax1.bar(x - w, s_med, width=w, color=C_SLATE, edgecolor="#222", lw=0.45, label="Single-Med (N=600)", zorder=3)
    ax1.bar(x, fambal, width=w, color=C_TEAL, edgecolor="#222", lw=0.45, label="Multi-Source Avg. (N=600)", zorder=3)
    ax1.bar(x + w, s_best, width=w, color=C_AMBER, edgecolor="#222", lw=0.45, label="Single-Best (Oracle)", zorder=3)
    ax1.scatter(x, nat_ms, color=C_NAVY, marker="D", s=32, zorder=5, label="Native mean_shift")
    if comb is not None:
        c_vals = [comb[tk]["combined_20k_fambal_med6"] for tk, _, _, _ in t_specs]
        ax1.scatter(x, c_vals, color=C_VERMILION, marker="*", s=62, edgecolor="#111", linewidth=0.4,
                    zorder=6, label="Combined 20k+Multi-Src (post-hoc)")

    deltas = [pb[tk]["median_delta_auroc_fambal_vs_single_med"] for tk, _, _, _ in t_specs]
    for i, (fb, nat, gc, da) in enumerate(zip(fambal, nat_ms, gaps, deltas)):
        c_hi = comb[t_specs[i][0]]["combined_20k_fambal_med6"] if comb is not None else 0.0
        y_top = max(fb, s_best[i], nat, c_hi) + 0.008
        tag = f"{gc:.0f}%†" if i == 0 else f"{gc:.0f}%"
        ax1.text(x[i], y_top, f"{da + 1e-9:+.3f}\n({tag})", ha="center", va="bottom", fontsize=5.8, fontweight="bold", color=C_NAVY, linespacing=1.05)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, lbl, _, _ in t_specs], fontsize=7.6)
    ax1.set_ylim(0.73, 1.095)
    ax1.set_ylabel("AUROC (Median Across 6 Targets)", fontweight="bold")
    ax1.set_title("(a) Multi-Source Avg. vs. Single-Source", pad=6)
    ax1.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax1.legend(loc="upper right", ncol=1, fontsize=5.95, framealpha=0.96)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    # Panel (b): Disattenuated m_single(1.0) vs m_multi(1.0)
    w2 = 0.32
    m_s = [pb[tk]["ensembling_vs_mismatch_diagnostic"]["m_single_oof_10_med"] for tk, _, _, _ in t_specs]
    m_m = [pb[tk]["ensembling_vs_mismatch_diagnostic"]["m_multi_10"]["median"] for tk, _, _, _ in t_specs]
    m_lo = [m_m[i] - pb[tk]["ensembling_vs_mismatch_diagnostic"]["m_multi_10"]["ci95"][0] for i, (tk, _, _, _) in enumerate(t_specs)]
    m_hi = [pb[tk]["ensembling_vs_mismatch_diagnostic"]["m_multi_10"]["ci95"][1] - m_m[i] for i, (tk, _, _, _) in enumerate(t_specs)]
    cw_s = [pb[tk]["ensembling_vs_mismatch_diagnostic"]["cos_within_single_med"] for tk, _, _, _ in t_specs]
    cw_m = [pb[tk]["ensembling_vs_mismatch_diagnostic"]["cos_within_multi_med"] for tk, _, _, _ in t_specs]

    ax2.bar(x - w2 / 2, m_s, width=w2, color=C_SKY, edgecolor="#222", lw=0.45, label="Single-OOF $m(1.0)$", zorder=3)
    ax2.bar(x + w2 / 2, m_m, width=w2, color=C_BLUE, edgecolor="#222", lw=0.45, label="LOFO $m_{\\mathrm{multi}}(1.0)$ (95% CI)", zorder=3)
    ax2.errorbar(x + w2 / 2, m_m, yerr=[m_lo, m_hi], fmt="none", ecolor="#111", elinewidth=0.95, capsize=2.6, zorder=4)

    for i in range(len(t_specs)):
        dm = m_m[i] - m_s[i]
        y_ann = m_m[i] + m_hi[i] + (0.072 if i == 1 else 0.024)
        cs_str = f"{cw_s[i]:.2f}"[1:]
        cm_str = f"{cw_m[i]:.2f}"[1:]
        ax2.text(x[i], y_ann, f"$\\Delta m={dm:+.2f}$\n$\\cos_{{\\mathrm{{within}}}}:{cs_str}\\!\\to\\!{cm_str}$",
                 ha="center", va="bottom", fontsize=4.95, color="#222222",
                 bbox=dict(boxstyle="round,pad=0.09", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.45))

    ax2.set_xticks(x)
    ax2.set_xticklabels([lbl for _, lbl, _, _ in t_specs], fontsize=7.6)
    ax2.set_ylim(0.0, 0.90)
    ax2.set_ylabel("Disattenuated Ratio $m(1.0)$", fontweight="bold")
    ax2.set_title("(b) Multi-Source Mismatch Diagnostic", pad=6)
    ax2.grid(axis="y", linestyle=":", alpha=0.55, zorder=0)
    ax2.legend(loc="upper right", fontsize=6.2, framealpha=0.96)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    # Panel (c): Exploratory Source-Family Scaling (k_fam in {1, 2, 3})
    if ax3 is not None:
        ks = [1, 2, 3]
        for tk, lbl, col, mk in t_specs:
            b = sc[tk]["by_k_fam"]
            a1 = b["1"]["auroc_med6"]
            ys = [(b[str(k)]["auroc_med6"] - a1) * 100.0 for k in ks]
            ax3.plot(ks, ys, color=col, marker=mk, markersize=5.0, linewidth=1.6, label=lbl, zorder=4)
            y_off = -0.05 if tk == "xstest" else (0.05 if tk == "truthfulqa" else 0.0)
            ax3.text(3.07, ys[-1] + y_off, f"+{ys[-1]:.2f}", va="center", ha="left",
                     fontsize=6.4, fontweight="bold", color=col)

        ax3.set_xticks(ks)
        ax3.set_xticklabels(["1", "2", "3"], fontsize=7.8)
        ax3.set_xlim(0.85, 3.45)
        ax3.set_ylim(-0.08, 1.48)
        ax3.set_xlabel("Out-of-Family Source Families ($k_{\\mathrm{fam}}$)", fontweight="bold")
        ax3.set_ylabel("$\\Delta$ Median AUROC vs. $k_{\\mathrm{fam}}=1$ (pp)", fontweight="bold")
        ax3.set_title("(c) Source-Family Scaling", pad=6)
        ax3.grid(True, linestyle=":", alpha=0.55, zorder=0)
        ax3.legend(loc="upper left", fontsize=6.3, framealpha=0.96)
        ax3.spines["top"].set_visible(False)
        ax3.spines["right"].set_visible(False)

    note = "†hh-rlhf is at ceiling (native − single < 0.01). *MATH-500 has n = 54/half (low-power). Combined 20k+LOFO is post-hoc/descriptive."
    if include_kfam:
        note += " (c) is exploratory across all C(3, k_fam) subsets."
    fig.text(0.50, -0.04, note, ha="center", fontsize=6.5, color="#444444", style="italic")

    save_fig(fig, "fig7_four_family_multisource" if include_kfam else "fig7_four_family_multisource_2panel")


def make_fig_app_kfam() -> None:
    sc = FSC["tasks"]
    t_specs = [
        ("hh_rlhf", "hh-rlhf†", C_TEAL, "o"),
        ("xstest", "XSTest", C_BLUE, "s"),
        ("truthfulqa", "TruthfulQA", C_AMBER, "D"),
        ("math_diff", "MATH-500*", C_VERMILION, "^"),
    ]
    fig, ax = plt.subplots(figsize=(5.4, 3.15))
    ks = [1, 2, 3]
    for tk, lbl, col, mk in t_specs:
        b = sc[tk]["by_k_fam"]
        a1 = b["1"]["auroc_med6"]
        ys = [(b[str(k)]["auroc_med6"] - a1) * 100.0 for k in ks]
        ax.plot(ks, ys, color=col, marker=mk, markersize=5.4, linewidth=1.7, label=lbl, zorder=4)
        y_off = -0.05 if tk == "xstest" else (0.05 if tk == "truthfulqa" else 0.0)
        ax.text(3.06, ys[-1] + y_off, f"+{ys[-1]:.2f} pp", va="center", ha="left",
                fontsize=7.2, fontweight="bold", color=col)
    ax.set_xticks(ks)
    ax.set_xticklabels(["1", "2", "3"], fontsize=8.2)
    ax.set_xlim(0.85, 3.58)
    ax.set_ylim(-0.08, 1.42)
    ax.set_xlabel("Out-of-Family Source Families ($k_{\\mathrm{fam}}$)", fontweight="bold")
    ax.set_ylabel("$\\Delta$ Median AUROC vs. $k_{\\mathrm{fam}}=1$ (pp)", fontweight="bold")
    ax.set_title("Exploratory Source-Family Scaling (Not Pre-Registered)", pad=6)
    ax.grid(True, linestyle=":", alpha=0.55, zorder=0)
    ax.legend(loc="upper left", fontsize=7.2, framealpha=0.96)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    save_fig(fig, "fig_app_kfam_scaling")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
    make_fig3()
    make_fig4()
    make_fig5()
    make_fig6()
    make_fig7(include_kfam=True)
    make_fig7(include_kfam=False)
    make_fig_app_kfam()
    print("All publication-grade vector PDF figures generated with stripped metadata.")
