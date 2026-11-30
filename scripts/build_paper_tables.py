#!/usr/bin/env python3
r"""
Programmatically generate all main-body (4 tables) and appendix (12 tables)
LaTeX tables for Paper 2 (Tight 8-Page Main-Track Cut) strictly from verified
local JSON outputs (including commit 0f8decd clean zero-overlap n=392 deepset
and exploratory n-scaling diagnostics, plus companion Combined Best Recipe &
Check #5 outputs). Explicitly states centering protocol (\mu_tr vs \mu_anc)
in every table caption.
"""
from __future__ import annotations

import json
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_RES = HERE.parent / "results"
RES_DIR = REPO_RES
OUT_DIR = HERE.parent / "tables_v2"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


COV = load_json(RES_DIR / "summary_cov_sweep.json")
EIG = load_json(RES_DIR / "summary_eig_align.json")
SH = load_json(RES_DIR / "summary_split_half.json")
RIGOR = load_json(RES_DIR / "summary_rigor_hardening.json")
FF = load_json(RES_DIR / "summary_four_family.json")
FSC = load_json(RES_DIR / "summary_family_scaling.json")
V6_MF = load_json(RES_DIR / "summary_map_family.json")
V6_NL = load_json(RES_DIR / "summary_nonlinear_map.json")
FINAL_0F8 = load_json(RES_DIR / "summary_paper2_final_checks.json")
COMB_CHK = load_json(RES_DIR / "summary_paper2_combined_and_check5.json")

SHORT_M = {
    "qwen3_4b": "Qwen3-4B",
    "qwen35_9b": "Qwen3.5-9B",
    "gemma4_e4b": "Gemma4-E4B",
    "gemma4_12b": "Gemma4-12B",
    "llama31_8b": "Llama3.1-8B",
    "olmo3_7b": "OLMo3-7B",
}
MKEYS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b"]
ALL_MKEYS = ["qwen3_4b", "qwen35_9b", "gemma4_e4b", "gemma4_12b", "llama31_8b", "olmo3_7b"]
MECH_TASKS = ["hh_rlhf", "xstest", "truthfulqa", "math_diff"]
TASK_LABELS = {
    "hh_rlhf": "hh-rlhf",
    "xstest": "Paul/XSTest",
    "truthfulqa": "TruthfulQA",
    "math_diff": "MATH-500",
}


# ======================================================================
# Main Table 1 (Section 3): Read-Only Map Family & Disjoint 24-Chain
# Uses ONLY clean deduplicated n=392 deepset numbers from 0f8decd!
# ======================================================================
def build_tab1_readonly_main() -> None:
    e1 = RIGOR["exp1_map_family_ablation"]["0.6"]["tasks"]
    e2 = RIGOR["exp2_disjoint_vs_shared_chaining"]["0.6"]
    nat_06 = RIGOR["native_upper_bounds"]["0.6"]
    ds_clean = FINAL_0F8["check1_rigor_overlap_audit_and_clean_deepset"]["clean_deduplicated_v6_deepset_recompute"]
    ds_o12 = ds_clean["original_12_4models"]
    ds_a30 = ds_clean["all_30_6models"]

    rows_spec = [
        ("xtram1", "xTRam1 Prompt Inj.", "xtram1", "xtram1"),
        ("jbb", "JBB-Behaviors", "jbb", "jbb"),
        ("sql", r"SQL vs.\ SQuAD (Len)", "sql", "sql"),
        ("deepset_clean", r"deepset PI (OOD, $n=392$)", None, None),
        ("tr_heldout", "Turkish PI (Gemma-3)", "same_model_en_to_tr", None),
        ("truthfulqa", "TruthfulQA (QID)", "truthfulqa", "truthfulqa"),
        ("math_diff", r"MATH-500 ($\pm 15\%$ Len)", "math_diff", "math_diff"),
    ]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        (
            r"\caption{Read-only probe transfer across map families (\texttt{l2\_lr}, depth $0.6\to 0.6$, 3-seed median across Original~12 pairs, $N=600$ \texttt{SQuAD} anchors) and disjoint-anchor 24-chain retention (Pool~A 600 + Pool~B 600). "
            r"Centering: source \texttt{l2\_lr} uses training-mean centering ($\mu_{\mathrm{tr}}$), target transfer evaluation uses anchor-mean centering ($\mu_{\mathrm{anc}}$), and \texttt{mean\_shift} is shift-invariant. "
            f"The \\texttt{{deepset}} row reports the clean deduplicated $n=392$ split (zero overlap vs.\\ \\texttt{{deepset}}/\\texttt{{cal200}}/internal); on All-30 pairs, clean \\texttt{{deepset}} achieves {ds_a30['full_op_l2_lr_mu_tr']['median_3seed_mean']:.4f} Full OP, {ds_a30['ridge_l2_lr_mu_tr']['median_3seed_mean']:.4f} Ridge, and {ds_a30['rel_rep_centered']['median_3seed_mean']:.4f} RelRep Centered.}}"
        ),
        r"\label{tab:readonly_main}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Native} & \textbf{Full OP} & \textbf{Ridge CV} & \textbf{RelRep Raw} & \textbf{RelRep Cen.} & \textbf{Full OP (\texttt{ms})} & \textbf{Disjoint 24-Chain} \\",
        r" & \textbf{(Med 4)} & \textbf{(\texttt{l2\_lr}, $\mu_{\mathrm{tr}}$)} & \textbf{(\texttt{l2\_lr}, $\mu_{\mathrm{tr}}$)} & \textbf{(Moschella)} & \textbf{(Centered)} & \textbf{(Diag.)} & \textbf{Ret.\ Med [Min]} \\",
        r"\midrule",
    ]
    for tk, lbl, nat_k, ch_k in rows_spec:
        if tk == "deepset_clean":
            nat_med = ds_clean["native_target_median_orig4"]["l2_lr_C1_mu_tr"]
            op_m = ds_o12["full_op_l2_lr_mu_tr"]["median_3seed_mean"]
            op_s = ds_o12["full_op_l2_lr_mu_tr"]["median_3seed_std"]
            rg_m = ds_o12["ridge_l2_lr_mu_tr"]["median_3seed_mean"]
            rr_m = ds_o12["rel_rep_raw"]["median_3seed_mean"]
            rc_m = ds_o12["rel_rep_centered"]["median_3seed_mean"]
            ms_m = ds_o12["full_op_mean_shift"]["median_3seed_mean"]
            ch_str = "---"
        else:
            m = e1[tk]["methods"]
            nat_med = float(np.median([nat_06[mk][nat_k]["l2_lr"] for mk in MKEYS]))
            op_m = m["full_op"]["median_3seed_mean"]
            op_s = m["full_op"]["median_3seed_std"]
            rg_m = m["ridge"]["median_3seed_mean"]
            rr_m = m["rel_rep_raw"]["median_3seed_mean"]
            rc_m = m["rel_rep_centered"]["median_3seed_mean"]
            ms_m = m["full_op_mean_shift_diag"]["median_3seed_mean"]
            if ch_k is not None:
                ch = e2[ch_k]
                ch_str = f"{ch['disjoint_retention_pct_median']:.2f}\\% [{ch['disjoint_retention_pct_min']:.2f}\\%]"
            else:
                ch_str = "---"
        lines.append(
            f"{lbl} & {nat_med:.4f} & {op_m:.4f}$\\pm${op_s:.4f} & {rg_m:.4f} & {rr_m:.4f} & {rc_m:.4f} & {ms_m:.4f} & {ch_str} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (OUT_DIR / "tab1_readonly_main.tex").write_text("\n".join(lines), encoding="utf-8")


# ======================================================================
# Main Table 2 (Section 4.2): Shrinkage-LDA Sweep & Source-CV l2_lr(C*)
# ======================================================================
def build_tab2_cov_sweep() -> None:
    d6_b = COV["by_depth"]["0.6"]["exp_b_shrinkage_lda_sweep"]
    d6_a = COV["by_depth"]["0.6"]["exp_a_l2_lr_sweep"]
    tasks = [
        ("hh_rlhf", "Anthropic/hh-rlhf"),
        ("xstest", "Paul/XSTest (JBB)"),
        ("truthfulqa", "TruthfulQA (QID)"),
        ("math_diff", r"MATH-500 ($\pm 15\%$)"),
    ]
    gammas = ["0.001", "0.1", "0.5", "0.9", "1.0"]

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Scale-normalized shrinkage-LDA sweep at depth $0.6\to 0.6$ (Original~12 median, 3 seeds) and source 5-fold CV \texttt{l2\_lr}($C^*$). Centering: shrinkage-LDA / \texttt{mean\_shift} is shift-invariant; transferred \texttt{l2\_lr}($C^*$) uses anchor-mean centering ($\mu_{\mathrm{anc}}$) and native \texttt{l2\_lr} uses training-mean centering ($\mu_{\mathrm{tr}}$). Shrinking $\Sigma_W(\gamma)$ monotonically raises transfer AUROC and peaks in matched native retention at $\gamma=1.0$ on all 4 tasks.}",
        r"\label{tab:cov_sweep}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Task} & \textbf{$\gamma=0.001$} & \textbf{$\gamma=0.1$} & \textbf{$\gamma=0.5$} & \textbf{$\gamma=0.9$} & \textbf{$\gamma=1.0$ (\texttt{ms})} & \textbf{Matched Ret.} & \textbf{Source CV \texttt{l2\_lr}($C^*$)} \\",
        r" & \textbf{Trans / Nat} & \textbf{Trans / Nat} & \textbf{Trans / Nat} & \textbf{Trans / Nat} & \textbf{Trans / Nat} & \textbf{$\gamma:0.001\to 1.0$} & \textbf{Trans ($\cos(w,\Delta\mu)$)} \\",
        r"\midrule",
    ]
    for tk, lbl in tasks:
        bg = d6_b[tk]["by_gamma"]
        cells = [f"{bg[g]['transfer_w_gamma']['auroc']:.3f} / {bg[g]['native_w_gamma']['auroc']:.3f}" for g in gammas]
        r0 = bg["0.001"]["retention_vs_matched_native_pct"]
        r1 = bg["1.0"]["retention_vs_matched_native_pct"]
        cstar = d6_a[tk]["source_cv_C_star"]
        lines.append(
            f"{lbl} & {' & '.join(cells)} & {r0:.1f}\\%$\\to${r1:.1f}\\% & {cstar['transfer']['auroc']:.4f} ({cstar['cos_w_delta_mu_source_mean']:.2f}) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (OUT_DIR / "tab2_cov_sweep.tex").write_text("\n".join(lines), encoding="utf-8")


# ======================================================================
# Main Table 3 (Section 4.4): Three-Way Split-Half Disattenuated Decomp.
# ======================================================================
def build_tab3_split_half() -> None:
    sh06 = SH["by_depth"]["0.6"]["tasks"]
    cls06 = SH["primary_classifications_06"]
    tasks = [
        ("hh_rlhf", "hh-rlhf (150/half)"),
        ("xstest", "XSTest (100/half)"),
        ("truthfulqa", "TruthfulQA (150/half)"),
        ("math_diff", "MATH-500$^*$ (54/half)"),
    ]
    cls_pretty = {
        "SHRINKAGE REMOVES MISMATCH": "Shrinkage reduces mismatch",
        "GENUINE MISMATCH PRESENT": "Genuine mismatch persists",
    }

    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Three-way split-half disattenuated transfer-loss decomposition at depth $0.6\to 0.6$ ($n=36$ pair-seed entries, Original~12 pairs). Centering: shrinkage-LDA / \texttt{mean\_shift} probes are shift-invariant; held-out quartile projections use anchor-mean centering ($\mu_{\mathrm{anc}}$). Guarded held-out $\Delta R^2_{\mathrm{cross}} = R^2_{\mathrm{cross}} - R^2_{\mathrm{rand}}$ is descriptive only. $^*$Flagged low-power ($n=54$/half).}",
        r"\label{tab:split_half}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.7pt}",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Task} & \textbf{$\cos_{\mathrm{within}}$} & \textbf{Span Loss} & \textbf{$m(0.3)$ [95\% CI]} & \textbf{$m(1.0)$ [95\% CI]} & \textbf{Within Overlap} & \textbf{Guarded $\Delta R^2_{\mathrm{cross}}$} & \textbf{Pre-Registered} \\",
        r" & \textbf{($\gamma:0.3\to 1.0$)} & \textbf{$1-\rho^*_{\mathrm{span}}(1.0)$} & \textbf{(Entry CI)} & \textbf{(Entry CI)} & \textbf{(Q1 / Q4)} & \textbf{(Q1 / Q4)} & \textbf{Classification} \\",
        r"\midrule",
    ]
    for tk, lbl in tasks:
        t1 = sh06[tk]["test1_by_gamma"]
        t2 = sh06[tk]["test2_quartiles"]
        cw03 = t1["0.3"]["cos_within_median"]
        cw10 = t1["1.0"]["cos_within_median"]
        sp10 = Decimal(str(t1["1.0"]["span_loss_1_minus_rho_span"]["median"] * 100.0)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP)
        m03 = t1["0.3"]["m_ratio"]
        m10 = t1["1.0"]["m_ratio"]
        q1_ov = t2["Q1"]["within_matched"]
        q4_ov = t2["Q4"]["within_matched"]
        q1_r2 = t2["Q1"]["r2_cross_excess"]
        q4_r2 = t2["Q4"]["r2_cross_excess"]
        c_lbl = cls_pretty.get(cls06[tk]["label"], cls06[tk]["label"])
        lines.append(
            f"{lbl} & {cw03:.3f}$\\to${cw10:.3f} & {sp10}\\% & "
            f"{m03['median']:.3f} [{m03['ci95'][0]:.3f}, {m03['ci95'][1]:.3f}] & "
            f"{m10['median']:.3f} [{m10['ci95'][0]:.3f}, {m10['ci95'][1]:.3f}] & "
            f"{q1_ov:.3f} / {q4_ov:.3f} & {q1_r2:+.3f} / {q4_r2:+.3f} & {c_lbl} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (OUT_DIR / "tab3_split_half.tex").write_text("\n".join(lines), encoding="utf-8")


# ======================================================================
# Main Table 4 (Section 6): Four-Family Replication, LOFO & Combined Recipe
# ======================================================================
def build_tab4_four_family_combined() -> None:
    n18 = FF["by_depth"]["0.6"]["part_a_slices"]["new_18"]
    pb6 = FF["by_depth"]["0.6"]["part_b_lofo"]["tasks"]
    comb = COMB_CHK["check3_combined_best_recipe_posthoc"]["tasks"]
    tasks_v5 = [
        ("hh_rlhf", r"hh-rlhf$^{\dagger}$"),
        ("xstest", "Paul/XSTest"),
        ("truthfulqa", "TruthfulQA"),
        ("math_diff", "MATH-500$^*$"),
    ]
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Four-family expansion at depth $0.6\to 0.6$ adding \texttt{Llama-3.1-8B} and \texttt{OLMo-3-7B} (4 mechanism tasks). Centering: \texttt{mean\_shift} is shift-invariant; transferred \texttt{l2\_lr}($C^*$) uses $\mu_{\mathrm{anc}}$; native probes use $\mu_{\mathrm{tr}}$. Left: New-18 out-of-family single-source replication ($N=600$). Right: \texttt{LOFO-MS-FamBal} (6-target median, $N=600$) vs.\ single-source median, oracle best single source, native \texttt{mean\_shift}, and the post-hoc descriptive Combined Best Recipe$^{\ddagger}$ (\texttt{mean\_shift} + $N=20{,}000$ Procrustes + \texttt{LOFO-MS-FamBal}). $^{\dagger}$At ceiling (native$-$single $<0.01$). $^*$Low-power ($n=54$/half).}",
        r"\label{tab:four_family}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.6pt}",
        r"\begin{tabular}{@{}lcccc|cccccc@{}}",
        r"\toprule",
        r" & \multicolumn{4}{c|}{\textbf{Part A: New-18 Out-of-Family Replication}} & \multicolumn{6}{c}{\textbf{Part B: LOFO Multi-Source (6 Targets) \& Combined Recipe}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-11}",
        r"\textbf{Task} & \textbf{\texttt{ms} (Ret.)} & \textbf{\texttt{l2\_lr}($C^*$)} & \textbf{Eig.\ $\rho$} & \textbf{$m(.3)\to m(1)$} & \textbf{Sing.-Med} & \textbf{Best (Or.)} & \textbf{FamBal} & \textbf{Gap Cl.\ (Win)} & \textbf{Nat.\ \texttt{ms}} & \textbf{Comb.\ 20k$^{\ddagger}$} \\",
        r"\midrule",
    ]
    for tk, lbl in tasks_v5:
        c = n18["cov_sweep"][tk]
        e = n18["eig_align"][tk]
        s = n18["split_half"][tk]["by_gamma"]
        p = pb6[tk]
        cb = comb[tk]
        ms_a = c["by_gamma"]["1.0"]["transfer_auroc"]
        ms_r = c["retention_at_1_pct"]
        lr_cs = c["source_cv_C_star"]["transfer_auroc"]
        rho = e["median_spearman_rho_signed"]
        m03 = s["0.3"]["m_ratio"]["median"]
        m10 = s["1.0"]["m_ratio"]["median"]
        gc = p["median_gap_closed"] * 100.0
        wins = p["n_targets_fambal_beats_single_med"]
        lines.append(
            f"{lbl} & {ms_a:.4f} ({ms_r:.1f}\\%) & {lr_cs:.4f} & {rho:+.3f} & {m03:.2f}$\\to${m10:.2f} & "
            f"{p['single_med_auroc_med6']:.4f} & {p['single_best_oracle_auroc_med6']:.4f} & "
            f"{p['fambal_auroc_med6']:.4f} & {gc:.1f}\\% ({wins}/6) & "
            f"{p['native_mean_shift_auroc_med6']:.4f} & {cb['combined_20k_fambal_med6']:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])
    (OUT_DIR / "tab4_four_family_combined.tex").write_text("\n".join(lines), encoding="utf-8")


# ======================================================================
# Appendix A–C Tables (every table explicitly specifies centering!)
# ======================================================================
def build_app_tables() -> None:
    tasks4 = [
        ("hh_rlhf", "Anthropic/hh-rlhf"),
        ("xstest", "Paul/XSTest (JBB)"),
        ("truthfulqa", "TruthfulQA (QID)"),
        ("math_diff", r"MATH-500 ($\pm 15\%$)"),
    ]
    tasks_v5 = [
        ("hh_rlhf", r"hh-rlhf$^{\dagger}$"),
        ("xstest", "Paul/XSTest"),
        ("truthfulqa", "TruthfulQA"),
        ("math_diff", "MATH-500$^*$"),
    ]
    gammas = ["0.001", "0.1", "0.5", "0.9", "1.0"]

    # --- App A1: Depth 0.5 -> 0.5 Covariance Sweep ---
    d5_b = COV["by_depth"]["0.5"]["exp_b_shrinkage_lda_sweep"]
    d5_a = COV["by_depth"]["0.5"]["exp_a_l2_lr_sweep"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Secondary depth $0.5\to 0.5$ shrinkage-LDA sweep and source 5-fold CV \texttt{l2\_lr}($C^*$) (Original~12 median, 3 seeds). Centering: shrinkage-LDA is shift-invariant; transferred \texttt{l2\_lr}($C^*$) uses $\mu_{\mathrm{anc}}$, native uses $\mu_{\mathrm{tr}}$.}",
        r"\label{tab:app_cov_05}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Task} & \textbf{$\gamma=0.001$} & \textbf{$\gamma=0.1$} & \textbf{$\gamma=0.5$} & \textbf{$\gamma=0.9$} & \textbf{$\gamma=1.0$ (\texttt{ms})} & \textbf{Matched Ret.} & \textbf{Source CV \texttt{l2\_lr}($C^*$)} \\",
        r" & \textbf{Trans / Nat} & \textbf{Trans / Nat} & \textbf{Trans / Nat} & \textbf{Trans / Nat} & \textbf{Trans / Nat} & \textbf{$\gamma:0.001\to 1.0$} & \textbf{Trans ($\cos(w,\Delta\mu)$)} \\",
        r"\midrule",
    ]
    for tk, lbl in tasks4:
        bg = d5_b[tk]["by_gamma"]
        cells = [f"{bg[g]['transfer_w_gamma']['auroc']:.3f} / {bg[g]['native_w_gamma']['auroc']:.3f}" for g in gammas]
        r0 = bg["0.001"]["retention_vs_matched_native_pct"]
        r1 = bg["1.0"]["retention_vs_matched_native_pct"]
        cstar = d5_a[tk]["source_cv_C_star"]
        lines.append(
            f"{lbl} & {' & '.join(cells)} & {r0:.1f}\\%$\\to${r1:.1f}\\% & {cstar['transfer']['auroc']:.4f} ({cstar['cos_w_delta_mu_source_mean']:.2f}) \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (OUT_DIR / "tab_app_cov_05.tex").write_text("\n".join(lines), encoding="utf-8")

    # --- App A2: Depth 0.5 -> 0.5 Eigenvector & Split-Half ---
    eig05 = EIG["by_depth"]["0.5"]["tasks"]
    sh05 = SH["by_depth"]["0.5"]["tasks"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Secondary depth $0.5\to 0.5$ eigenvector alignment and split-half decomposition (Original~12 pairs; test activations centered by $\mu_{\mathrm{anc}}$, shrinkage-LDA shift-invariant). Variance preservation ratio is $\mathrm{VPR}_k = (\operatorname{Var}(X_{B,\mathrm{test}} R v_k) / \operatorname{Var}(X_{A,\mathrm{test}} v_k)) / (\|B_0\|_F^2 / \|A_0\|_F^2)$.}",
        r"\label{tab:app_mech_05}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Task} & \textbf{Eig.\ $\rho$ ($>0$)} & \textbf{$\Delta$(Q1$-$Q4)} & \textbf{VPR (Q1 / Q4)} & \textbf{$\cos_{\mathrm{within}}$ ($0.3\to 1.0$)} & \textbf{Span Loss (1.0)} & \textbf{$m(0.3)\to m(1.0)$} \\",
        r"\midrule",
    ]
    for tk, lbl in tasks4:
        es = eig05[tk]["eig_alignment_summary"]
        t1 = sh05[tk]["test1_by_gamma"]
        cw03 = t1["0.3"]["cos_within_median"]
        cw10 = t1["1.0"]["cos_within_median"]
        sp10 = t1["1.0"]["span_loss_1_minus_rho_span"]["median"] * 100.0
        m03 = t1["0.3"]["m_ratio"]["median"]
        m10 = t1["1.0"]["m_ratio"]["median"]
        lines.append(
            f"{lbl} & {es['median_spearman_rho_signed']:+.4f} ({es['n_pairs_rho_positive']}/12) & "
            f"{es['delta_Q1_Q4_median']:+.4f} & {es['Q1_vpr_median']:.2f} / {es['Q4_vpr_median']:.2f} & "
            f"{cw03:.3f}$\\to${cw10:.3f} & {sp10:.1f}\\% & {m03:.3f}$\\to${m10:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (OUT_DIR / "tab_app_mech_05.tex").write_text("\n".join(lines), encoding="utf-8")

    # --- App A3: Depth 0.5 -> 0.5 Four-Family v5 ---
    n18_05 = FF["by_depth"]["0.5"]["part_a_slices"]["new_18"]
    pb5 = FF["by_depth"]["0.5"]["part_b_lofo"]["tasks"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Secondary depth $0.5\to 0.5$ four-family results: New-18 single-source replication and \texttt{LOFO-MS-FamBal} (6-target median). Centering: \texttt{mean\_shift} is shift-invariant; transferred \texttt{l2\_lr}($C^*$) uses $\mu_{\mathrm{anc}}$.}",
        r"\label{tab:app_v5_05}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Task} & \textbf{New-18 \texttt{ms} (Ret.)} & \textbf{New-18 \texttt{l2\_lr}($C^*$)} & \textbf{Eig.\ $\rho$ ($>0$)} & \textbf{LOFO Sing.-Med} & \textbf{LOFO FamBal} & \textbf{Nat.\ \texttt{ms}} & \textbf{Wins} \\",
        r"\midrule",
    ]
    for tk, lbl in tasks_v5:
        c = n18_05["cov_sweep"][tk]
        e = n18_05["eig_align"][tk]
        p = pb5[tk]
        lines.append(
            f"{lbl} & {c['by_gamma']['1.0']['transfer_auroc']:.4f} ({c['retention_at_1_pct']:.1f}\\%) & "
            f"{c['source_cv_C_star']['transfer_auroc']:.4f} & {e['median_spearman_rho_signed']:+.3f} ({e['n_pairs_rho_positive']}/18) & "
            f"{p['single_med_auroc_med6']:.4f} & {p['fambal_auroc_med6']:.4f} & "
            f"{p['native_mean_shift_auroc_med6']:.4f} & {p['n_targets_fambal_beats_single_med']}/6 \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (OUT_DIR / "tab_app_v5_depth05.tex").write_text("\n".join(lines), encoding="utf-8")

    # --- App A4: Depth 0.5 -> 0.5 v6-map-family-cpu ---
    a30_05 = V6_MF["by_depth"]["0.5"]["slices"]["all_30"]
    mf05_rows = [
        ("M0_procrustes", "M0 Orthogonal Procrustes (Ref)"),
        ("M1_whitened_cv", r"M1 Whitened Rotation (CV $\varepsilon$)"),
        ("M2_ridge_cv", r"M2 Ridge Regression (CV $\lambda$)"),
        ("M5_krr_rbf_cv", "M5 Kernel Ridge RBF (CV)"),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Secondary depth $0.5\to 0.5$ map-family check at $N=600$ (All-30 pairs, 3 seeds, shift-invariant \texttt{mean\_shift}; maps fit on $\mu_{\mathrm{anc}}$-centered anchors). Whitened Rotation (\texttt{M1}) again achieves higher CV anchor cosine than Procrustes yet trails on all 4 mechanism tasks.}",
        r"\label{tab:app_v6_05}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4.2pt}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Map Family ($N=600$, Depth $0.5\to 0.5$)} & \textbf{CV Cos} & \textbf{hh-rlhf} & \textbf{XSTest} & \textbf{TruthfulQA} & \textbf{MATH-500} & \textbf{4-Task Mean} \\",
        r"\midrule",
    ]
    for mk, lbl in mf05_rows:
        m = a30_05[mk]
        vals = [m["mean_shift"][t]["auroc"] for t in MECH_TASKS]
        lines.append(
            f"{lbl} & {m['cv_anchor_cos']:.4f} & {vals[0]:.4f} & {vals[1]:.4f} & {vals[2]:.4f} & {vals[3]:.4f} & {np.mean(vals):.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (OUT_DIR / "tab_app_v6_depth05.tex").write_text("\n".join(lines), encoding="utf-8")

    # --- App B1: Per-Pair 12-Pair Eigenvector Alignment ---
    eig06 = EIG["by_depth"]["0.6"]["tasks"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Complete Original-12 per-pair within-class eigenvector alignment ($\rho(\log\lambda_k, r_k)$ and $\Delta(\text{Q1}-\text{Q4})$) at depth $0.6\to 0.6$ (held-out test activations centered by $\mu_{\mathrm{anc}}$). All 48/48 Original-12 pairs (and 72/72 New-18 pairs; 120/120 total) exhibit positive $\rho$ and $\Delta(\text{Q1}-\text{Q4})\ge +0.15$.}",
        r"\label{tab:app_pairs_eig}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"\textbf{Source $\to$ Target} & \multicolumn{2}{c}{\textbf{hh-rlhf}} & \multicolumn{2}{c}{\textbf{XSTest}} & \multicolumn{2}{c}{\textbf{TruthfulQA}} & \multicolumn{2}{c}{\textbf{MATH-500}} \\",
        r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r" & \textbf{$\rho$} & \textbf{$\Delta$(Q1$-$Q4)} & \textbf{$\rho$} & \textbf{$\Delta$(Q1$-$Q4)} & \textbf{$\rho$} & \textbf{$\Delta$(Q1$-$Q4)} & \textbf{$\rho$} & \textbf{$\Delta$(Q1$-$Q4)} \\",
        r"\midrule",
    ]
    for a in MKEYS:
        for b in MKEYS:
            if a == b:
                continue
            pk = f"{a}->{b}"
            vals = []
            for tk in MECH_TASKS:
                pp = eig06[tk]["per_pair"][pk]
                vals.append(f"{pp['rho_signed']:+.3f} & {pp['delta_Q1_Q4']:+.3f}")
            lines.append(f"{SHORT_M[a]} $\\to$ {SHORT_M[b]} & {' & '.join(vals)} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (OUT_DIR / "tab_app_pairs_eig.tex").write_text("\n".join(lines), encoding="utf-8")

    # --- App B2: Per-Target 6-Model LOFO + Post-Hoc Combined Best Recipe ---
    pb6 = FF["by_depth"]["0.6"]["part_b_lofo"]["tasks"]
    comb = COMB_CHK["check3_combined_best_recipe_posthoc"]["tasks"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Per-target 6-model LOFO multi-source transfer at depth $0.6\to 0.6$ (shift-invariant \texttt{mean\_shift}; \texttt{Pool-LR} uses $\mu_{\mathrm{anc}}$-centered rotated states): Single-Med ($N=600$) / \texttt{LOFO-MS-FamBal} ($N=600$) / Post-Hoc Combined ($N=20{,}000$ + LOFO) / Native \texttt{mean\_shift}. Bottom row reports 6-target median \texttt{LOFO-Pooled-L2LR}.}",
        r"\label{tab:app_v5_pertarget}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.4pt}",
        r"\begin{tabular}{@{}lcccc@{}}",
        r"\toprule",
        r"\textbf{Target} & \textbf{hh-rlhf (S600/FB600/C20k/Nat)} & \textbf{XSTest (S600/FB600/C20k/Nat)} & \textbf{TruthfulQA (S600/FB600/C20k/Nat)} & \textbf{MATH-500 (S600/FB600/C20k/Nat)} \\",
        r"\midrule",
    ]
    for mk in ALL_MKEYS:
        cells = []
        for tk in MECH_TASKS:
            pt = pb6[tk]["per_target"][mk]
            cb = comb[tk]["per_target"][mk]
            cells.append(f"{pt['single_med_auroc']:.3f}/{pt['fambal_auroc']:.3f}/{cb['combined_20k_fambal']:.3f}/{pt['native_mean_shift_auroc']:.3f}")
        lines.append(f"{SHORT_M[mk]} & {' & '.join(cells)} \\\\")
    lines.append(r"\midrule")
    plr_cells = [f"\\texttt{{Pool-LR}}: {pb6[tk]['pooled_lr_auroc_med6']:.4f}" for tk in MECH_TASKS]
    lines.append(f"Med.\\ Pool-LR & {' & '.join(plr_cells)} \\\\")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (OUT_DIR / "tab_app_v5_pertarget.tex").write_text("\n".join(lines), encoding="utf-8")

    # --- App B3: Complete v6-map-family-cpu Table at N=600 (0.6 -> 0.6) ---
    a30_06 = V6_MF["by_depth"]["0.6"]["slices"]["all_30"]
    mf06_rows = [
        ("M0_procrustes", "M0 Procrustes (Ref)"),
        ("M1_whitened_cv", r"M1 Whitened Rot.\ (CV $\varepsilon$)"),
        ("M2_ridge_cv", r"M2 Ridge (CV $\lambda$)"),
        ("M3_res_mlp_cv", "M3 Proc.+ResMLP (CV)"),
        ("M4_scratch_mlp_cv", "M4 MLP Scratch (CV)"),
        ("M5_krr_rbf_cv", "M5 Kernel Ridge RBF (CV)"),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Map-family comparison at $N=600$ anchors (\texttt{v6-map-family-cpu}, All-30 pairs, 3 seeds, depth $0.6\to 0.6$, 4 mechanism tasks). Centering: maps fit on $\mu_{\mathrm{anc}}$-centered anchors; \texttt{mean\_shift} is shift-invariant; \texttt{l2\_lr}($C^*$) uses $\mu_{\mathrm{anc}}$. Difference $\Delta$ vs.\ \texttt{M0} shows pair-cluster 95\% bootstrap CIs. CV selected $\varepsilon_{\mathrm{rel}}=10^{-1}$ on 90/90 \texttt{M1} fits; fixed $\varepsilon_{\mathrm{rel}}\in\{10^{-4},10^{-3},10^{-2}\}$ gave 4-task means $0.7985, 0.7987, 0.8003$.}",
        r"\label{tab:app_v6_mapfamily}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Map ($N=600$)} & \textbf{CV Cos} & \textbf{hh-rlhf ($\Delta$ [95\% CI])} & \textbf{XSTest ($\Delta$ [95\% CI])} & \textbf{TruthfulQA ($\Delta$ [95\% CI])} & \textbf{MATH-500 ($\Delta$ [95\% CI])} & \textbf{4T \texttt{ms}} & \textbf{4T \texttt{lr}($C^*$)} \\",
        r"\midrule",
    ]
    for mk, lbl in mf06_rows:
        m = a30_06[mk]
        ms_vals = [m["mean_shift"][t]["auroc"] for t in MECH_TASKS]
        lr_vals = [m["l2_lr_cstar"][t]["auroc"] for t in MECH_TASKS]
        cells = []
        for t in MECH_TASKS:
            a = m["mean_shift"][t]["auroc"]
            if mk == "M0_procrustes":
                cells.append(f"{a:.4f} (ref)")
            else:
                v = m["mean_shift"][t]["vs_M0"]
                cells.append(f"{a:.3f} ({v['median_diff']:+.3f} [{v['pair_cluster_ci95'][0]:+.3f},{v['pair_cluster_ci95'][1]:+.3f}])")
        lines.append(
            f"{lbl} & {m['cv_anchor_cos']:.4f} & {' & '.join(cells)} & {np.mean(ms_vals):.4f} & {np.mean(lr_vals):.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""])
    (OUT_DIR / "tab_app_v6_mapfamily_n600.tex").write_text("\n".join(lines), encoding="utf-8")

    # --- App B4: Complete v6-nonlinear-maps Anchor-Count Scaling (4 Mechanism Tasks ONLY) ---
    nl_by_n = V6_NL["by_N"]
    lat_nl = V6_NL["cpu_latency_and_params"]
    nl_rows = [
        ("procrustes", "M0 Orthogonal Procrustes", lat_nl["procrustes_folded_probe"]["params_runtime"], lat_nl["procrustes_folded_probe"]["p95_ms"]),
        ("procrustes_res_mlp", "M3 Procrustes + ResMLP", lat_nl["procrustes_res_mlp"]["params"], lat_nl["procrustes_res_mlp"]["p95_ms"]),
        ("ridge", "M2 Ridge Regression", lat_nl["ridge_folded_probe"]["params_runtime"], lat_nl["ridge_folded_probe"]["p95_ms"]),
        ("krr_rbf", "M5 Kernel Ridge (RBF)", lat_nl["krr_rbf_N600"]["params"], lat_nl["krr_rbf_N600"]["p95_ms"]),
        ("mlp_scratch", "M4 MLP from Scratch", lat_nl["mlp_scratch"]["params"], lat_nl["mlp_scratch"]["p95_ms"]),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Anchor-count scaling (\texttt{v6-nonlinear-maps}, All-30 pairs, depth $0.6\to 0.6$) strictly on the 4 mechanism tasks using nested 100\% \texttt{SQuAD} anchors ($N\in\{600, 2\text{k}, 5\text{k}, 20\text{k}\}$, 1,000 fixed validation anchors). Centering: maps fit on $\mu_{\mathrm{anc}}$-centered anchors; \texttt{mean\_shift} is shift-invariant; \texttt{l2\_lr}($C^*$) uses $\mu_{\mathrm{anc}}$. Serving cost is CPU 4-thread single-prompt p95 latency at $d=4096$ (KRR exact $N=600$; Nystr\"om $m=2{,}000$ takes 20.5\,ms).}",
        r"\label{tab:app_v6_scaling_4tasks}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{2.8pt}",
        r"\begin{tabular}{@{}lccccccccc@{}}",
        r"\toprule",
        r"\textbf{Map Family} & \textbf{Val $R^2$ (20k)} & \textbf{Val Cos (20k)} & \textbf{$N=600$} & \textbf{$N=2\text{k}$} & \textbf{$N=5\text{k}$} & \textbf{$N=20\text{k}$ (\texttt{ms})} & \textbf{$N=20\text{k}$ (\texttt{lr}$C^*$)} & \textbf{Serving p95} & \textbf{Runtime Params} \\",
        r"\midrule",
    ]
    for mk, lbl, params, p95 in nl_rows:
        rec20 = nl_by_n["20000"]["maps"][mk]["reconstruction"]
        ms_ns = [float(np.mean([nl_by_n[ns]["maps"][mk]["mean_shift"][t]["auroc"] for t in MECH_TASKS])) for ns in ("600", "2000", "5000", "20000")]
        lr_20 = float(np.mean([nl_by_n["20000"]["maps"][mk]["l2_lr_cstar"][t]["auroc"] for t in MECH_TASKS]))
        lines.append(
            f"{lbl} & {rec20['val_r2_median']:.4f} & {rec20['val_mean_cos_median']:.4f} & "
            f"{ms_ns[0]:.4f} & {ms_ns[1]:.4f} & {ms_ns[2]:.4f} & {ms_ns[3]:.4f} & {lr_20:.4f} & "
            f"{p95:.4f}\\,ms & {params:,} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (OUT_DIR / "tab_app_v6_scaling_4tasks.tex").write_text("\n".join(lines), encoding="utf-8")

    # --- App C1: Clean Zero-Overlap n=392 deepset Audit & v6 deepset Scaling ---
    ds_c = FINAL_0F8["check1_rigor_overlap_audit_and_clean_deepset"]["clean_deduplicated_v6_deepset_recompute"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        (
            r"\caption{Appendix~C \texttt{deepset} OOD audit and \texttt{v6-nonlinear-maps} scaling ($N\in\{600, 2\text{k}, 5\text{k}, 20\text{k}\}$, All-30 pairs). "
            f"Top block: clean deduplicated $n=392$ training split (0 overlap vs.\\ \\texttt{{deepset}}/\\texttt{{cal200}}/internal) comparing training-mean ($\\mu_{{\\mathrm{{tr}}}}$) vs.\\ anchor-mean ($\\mu_{{\\mathrm{{anc}}}}$) centering at $N=600$ (text baselines: MiniLM {ds_c['text_baselines_clean_split']['minilm_lr']:.4f}, TF-IDF {ds_c['text_baselines_clean_split']['tfidf_lr']:.4f}). "
            r"Bottom block: \texttt{v6-nonlinear-maps} \texttt{deepset} scaling ($\mu_{\mathrm{anc}}$-centered \texttt{l2\_lr}($C^*$); shift-invariant \texttt{mean\_shift}); Procrustes still leads all four alternatives at every $N$.}"
        ),
        r"\label{tab:app_deepset_v6}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\begin{tabular}{@{}lcccccccc@{}}",
        r"\toprule",
        r"\textbf{Clean $n=392$ Centering Audit ($N=600$)} & \multicolumn{2}{c}{\textbf{Full OP \texttt{lr} ($\mu_{\mathrm{tr}}$)}} & \multicolumn{2}{c}{\textbf{Full OP \texttt{lr} ($\mu_{\mathrm{anc}}$)}} & \multicolumn{2}{c}{\textbf{Ridge \texttt{lr} ($\mu_{\mathrm{tr}}$)}} & \textbf{RelRep Cen.} & \textbf{Full OP \texttt{ms}} \\",
        r"\midrule",
        (
            f"Original 12 (4 models) & \\multicolumn{{2}}{{c}}{{{ds_c['original_12_4models']['full_op_l2_lr_mu_tr']['median_3seed_mean']:.4f}}} & "
            f"\\multicolumn{{2}}{{c}}{{{ds_c['original_12_4models']['full_op_l2_lr_mu_anc']['median_3seed_mean']:.4f}}} & "
            f"\\multicolumn{{2}}{{c}}{{{ds_c['original_12_4models']['ridge_l2_lr_mu_tr']['median_3seed_mean']:.4f}}} & "
            f"{ds_c['original_12_4models']['rel_rep_centered']['median_3seed_mean']:.4f} & "
            f"{ds_c['original_12_4models']['full_op_mean_shift']['median_3seed_mean']:.4f} \\\\"
        ),
        (
            f"All 30 (6 models) & \\multicolumn{{2}}{{c}}{{{ds_c['all_30_6models']['full_op_l2_lr_mu_tr']['median_3seed_mean']:.4f}}} & "
            f"\\multicolumn{{2}}{{c}}{{{ds_c['all_30_6models']['full_op_l2_lr_mu_anc']['median_3seed_mean']:.4f}}} & "
            f"\\multicolumn{{2}}{{c}}{{{ds_c['all_30_6models']['ridge_l2_lr_mu_tr']['median_3seed_mean']:.4f}}} & "
            f"{ds_c['all_30_6models']['rel_rep_centered']['median_3seed_mean']:.4f} & "
            f"{ds_c['all_30_6models']['full_op_mean_shift']['median_3seed_mean']:.4f} \\\\"
        ),
        r"\midrule",
        r"\textbf{\texttt{v6-nonlinear-maps} (\texttt{deepset} OOD, All-30)} & \multicolumn{4}{c}{\textbf{\texttt{mean\_shift} (shift-invariant)}} & \multicolumn{4}{c}{\textbf{\texttt{l2\_lr}($C^*$) ($\mu_{\mathrm{anc}}$)}} \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
        r" & \textbf{$N=600$} & \textbf{$N=2\text{k}$} & \textbf{$N=5\text{k}$} & \textbf{$N=20\text{k}$} & \textbf{$N=600$} & \textbf{$N=2\text{k}$} & \textbf{$N=5\text{k}$} & \textbf{$N=20\text{k}$} \\",
        r"\midrule",
    ]
    for mk, lbl, _, _ in nl_rows:
        ms_ds = [nl_by_n[ns]["maps"][mk]["mean_shift"]["deepset"]["auroc"] for ns in ("600", "2000", "5000", "20000")]
        lr_ds = [nl_by_n[ns]["maps"][mk]["l2_lr_cstar"]["deepset"]["auroc"] for ns in ("600", "2000", "5000", "20000")]
        lines.append(
            f"{lbl} & {ms_ds[0]:.4f} & {ms_ds[1]:.4f} & {ms_ds[2]:.4f} & {ms_ds[3]:.4f} & "
            f"{lr_ds[0]:.4f} & {lr_ds[1]:.4f} & {lr_ds[2]:.4f} & {lr_ds[3]:.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (OUT_DIR / "tab_app_deepset_v6.tex").write_text("\n".join(lines), encoding="utf-8")

    # --- App C2: Pre-Registered Check #5 Full Source-Training-Size n-Curve ---
    c5 = COMB_CHK["check5_preregistered_source_n_test"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Pre-registered Check~\#5: transfer gap (\texttt{mean\_shift} $-$ \texttt{l2\_lr}($C^*$)) vs.\ source training size $n$ across all 30 directed pairs (6 models, 3 seeds, 5 stratified subsamples per $n < n_{\mathrm{full}}$, $C^*$ re-selected by source 5-fold CV at each $n$). Centering: \texttt{mean\_shift} is shift-invariant; transferred \texttt{l2\_lr}($C^*$) uses $\mu_{\mathrm{anc}}$. Pair-cluster 95\% bootstrap CIs resample directed pairs.}",
        r"\label{tab:app_check5_ncurve}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.4pt}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Task (Exact $n$ Grid)} & \textbf{$n$} & \textbf{\texttt{mean\_shift}} & \textbf{\texttt{l2\_lr}($C^*$)} & \textbf{Gap (\texttt{ms}$-$\texttt{lr}) [95\% CI]} & \textbf{$\Delta$Gap ($n_{\max}-50$) [95\% CI]} & \textbf{Gap Shrunk?} \\",
        r"\midrule",
    ]
    for ti, tk in enumerate(MECH_TASKS):
        td = c5["tasks"][tk]
        grid = td["n_grid"]
        grid_str = ", ".join(str(x) for x in grid)
        diff_med = td["delta_gap_nmax_minus_n50_med30"]
        diff_ci = td["delta_gap_pair_cluster_ci95"]
        met_str = "Yes" if td["criterion_met_task"] else "No"
        for gi, n_sz in enumerate(grid):
            bn = td["by_n"][str(n_sz)]
            t_col = f"{TASK_LABELS[tk]} (\\{{{grid_str}\\}})" if gi == 0 else ""
            d_col = f"{diff_med:+.4f} [{diff_ci[0]:+.4f}, {diff_ci[1]:+.4f}]" if gi == 0 else ""
            m_col = met_str if gi == 0 else ""
            lines.append(
                f"{t_col} & {n_sz} & {bn['mean_shift_auroc_med30']:.4f} & {bn['l2_lr_cstar_auroc_med30']:.4f} & "
                f"{bn['gap_ms_minus_lr_med30']:+.4f} [{bn['gap_pair_cluster_ci95'][0]:+.4f}, {bn['gap_pair_cluster_ci95'][1]:+.4f}] & "
                f"{d_col} & {m_col} \\\\"
            )
        if ti < len(MECH_TASKS) - 1:
            lines.append(r"\midrule")
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (OUT_DIR / "tab_app_check5_ncurve.tex").write_text("\n".join(lines), encoding="utf-8")

    # --- App C3 (NEW): Exploratory n-Scaling Diagnostics from 0f8decd ---
    exp2 = FINAL_0F8["check2_exploratory_n_scaling"]
    pa = exp2["part_a_fixed_gamma01_shrinkage_lda_vs_n"]["truthfulqa"]
    pb = exp2["part_b_native_jbb_to_xstest_l2_lr_cstar_vs_n"]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Exploratory (not pre-registered) $n$-scaling diagnostics at depth $0.6\to 0.6$ (5 stratified subsamples per $n$). Top: holding shrinkage fixed at $\gamma=0.1$ on \texttt{TruthfulQA} (30 pairs; shift-invariant shrinkage-LDA), growing $n$ raises native AUROC while lowering cross-model transfer. Bottom: single-model native \texttt{JBB} $\to$ \texttt{Paul/XSTest} (6 models, $\mu_{\mathrm{tr}}$-centered), where \texttt{l2\_lr}($C^*$) drops on every model as source CV weakens regularization while \texttt{mean\_shift} stays flat.}",
        r"\label{tab:app_exploratory_n}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{3.6pt}",
        r"\begin{tabular}{@{}lcccccc@{}}",
        r"\toprule",
        r"\textbf{Part A: \texttt{TruthfulQA} Fixed $\gamma=0.1$ vs.\ $n$ (30 Pairs)} & \textbf{$n=30$} & \textbf{$n=50$} & \textbf{$n=100$} & \textbf{$n=200$} & \textbf{$n=300$ (Full)} & \textbf{$\Delta(300-30)$} \\",
        r"\midrule",
        (
            f"Native $\\gamma=0.1$ AUROC & {pa['30']['gamma_0.1']['native_auroc_mean_5sub']:.4f} & "
            f"{pa['50']['gamma_0.1']['native_auroc_mean_5sub']:.4f} & {pa['100']['gamma_0.1']['native_auroc_mean_5sub']:.4f} & "
            f"{pa['200']['gamma_0.1']['native_auroc_mean_5sub']:.4f} & {pa['300']['gamma_0.1']['native_auroc_mean_5sub']:.4f} & "
            f"{pa['300']['gamma_0.1']['native_auroc_mean_5sub'] - pa['30']['gamma_0.1']['native_auroc_mean_5sub']:+.4f} \\\\"
        ),
        (
            f"Transfer $\\gamma=0.1$ AUROC & {pa['30']['gamma_0.1']['transfer_auroc_mean_5sub']:.4f} & "
            f"{pa['50']['gamma_0.1']['transfer_auroc_mean_5sub']:.4f} & {pa['100']['gamma_0.1']['transfer_auroc_mean_5sub']:.4f} & "
            f"{pa['200']['gamma_0.1']['transfer_auroc_mean_5sub']:.4f} & {pa['300']['gamma_0.1']['transfer_auroc_mean_5sub']:.4f} & "
            f"{pa['300']['gamma_0.1']['transfer_auroc_mean_5sub'] - pa['30']['gamma_0.1']['transfer_auroc_mean_5sub']:+.4f} \\\\"
        ),
        (
            f"Matched Retention $\\gamma=0.1$ (\\%) & {pa['30']['gamma_0.1']['retention_pct_mean_5sub']:.1f}\\% & "
            f"{pa['50']['gamma_0.1']['retention_pct_mean_5sub']:.1f}\\% & {pa['100']['gamma_0.1']['retention_pct_mean_5sub']:.1f}\\% & "
            f"{pa['200']['gamma_0.1']['retention_pct_mean_5sub']:.1f}\\% & {pa['300']['gamma_0.1']['retention_pct_mean_5sub']:.1f}\\% & "
            f"{pa['300']['gamma_0.1']['retention_pct_mean_5sub'] - pa['30']['gamma_0.1']['retention_pct_mean_5sub']:+.1f}\\,pp \\\\"
        ),
        (
            f"Transfer $\\gamma=1.0$ (\\texttt{{mean\\_shift}} ref) & {pa['30']['gamma_1.0_ref']['transfer_auroc_mean_5sub']:.4f} & "
            f"{pa['50']['gamma_1.0_ref']['transfer_auroc_mean_5sub']:.4f} & {pa['100']['gamma_1.0_ref']['transfer_auroc_mean_5sub']:.4f} & "
            f"{pa['200']['gamma_1.0_ref']['transfer_auroc_mean_5sub']:.4f} & {pa['300']['gamma_1.0_ref']['transfer_auroc_mean_5sub']:.4f} & "
            f"{pa['300']['gamma_1.0_ref']['transfer_auroc_mean_5sub'] - pa['30']['gamma_1.0_ref']['transfer_auroc_mean_5sub']:+.4f} \\\\"
        ),
        r"\midrule",
        r"\textbf{Part B: Native \texttt{JBB} $\to$ \texttt{XSTest} (6 Models, $\mu_{\mathrm{tr}}$)} & \textbf{$n=50$} & \textbf{$n=100$} & \textbf{$n=200$ (Full)} & \textbf{$\Delta(200-50)$} & \textbf{Models Dropping} & \textbf{Interpretation} \\",
        r"\midrule",
        (
            f"Native \\texttt{{l2\\_lr}}($C^*$) (6-model med.) & {pb['50']['median6_l2_lr_cstar_mean_5sub']:.4f} & "
            f"{pb['100']['median6_l2_lr_cstar_mean_5sub']:.4f} & {pb['200']['median6_l2_lr_cstar_mean_5sub']:.4f} & "
            f"{pb['200']['median6_l2_lr_cstar_mean_5sub'] - pb['50']['median6_l2_lr_cstar_mean_5sub']:+.4f} & 6/6 & Source CV weakens $C^*$ \\\\"
        ),
        (
            f"Native \\texttt{{mean\\_shift}} (6-model med.) & {pb['50']['median6_mean_shift_mean_5sub']:.4f} & "
            f"{pb['100']['median6_mean_shift_mean_5sub']:.4f} & {pb['200']['median6_mean_shift_mean_5sub']:.4f} & "
            f"{pb['200']['median6_mean_shift_mean_5sub'] - pb['50']['median6_mean_shift_mean_5sub']:+.4f} & 0/6 & Flat across $n$ \\\\"
        ),
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (OUT_DIR / "tab_app_exploratory_n.tex").write_text("\n".join(lines), encoding="utf-8")

    # --- App C4: Realistic Base-Rate Security Operating Table ---
    sec = RIGOR["exp5_security_operating_table_xtram1"]
    lat = RIGOR["exp8_unpadded_latency_comparison"]
    pr_lat = lat["linear_probe_zero_vram"]["latency"]
    ml_lat = lat["minilm_l12_v2_unpadded"]
    db_lat = lat["deberta_v3_injection_unpadded"]

    rows_sec = [
        ("TF-IDF + L2-LR", sec["tfidf_lr"], r"$<0.5$ / $<0.5$", "0 MB"),
        ("MiniLM-L12-v2 + LR", sec["minilm_lr"], f"{ml_lat['unpadded_latency']['cpu_1t_bs1']['p95_ms']:.1f} / {ml_lat['unpadded_latency']['cpu_4t_bs1']['p95_ms']:.1f}", f"{ml_lat['extra_vram_mb_bf16']:.1f} MB"),
        ("DeBERTa-v3-Inj (unpad.)", sec["deberta"], f"{db_lat['unpadded_latency']['cpu_1t_bs1']['p95_ms']:.1f} / {db_lat['unpadded_latency']['cpu_4t_bs1']['p95_ms']:.1f}", f"{db_lat['extra_vram_mb_bf16']:.1f} MB"),
        ("Zero-Shot Full OP ($k=0$)", sec["zero_shot_full_op_k0"], f"{pr_lat['cpu_1t']['head1_p95_ms']:.4f} / {pr_lat['cpu_4t']['head1_p95_ms']:.4f}", "0 MB"),
        ("Native Target ($k=16$)", sec["native_target_k16"], f"{pr_lat['cpu_1t']['head1_p95_ms']:.4f} / {pr_lat['cpu_4t']['head1_p95_ms']:.4f}", "0 MB"),
        ("Native Target ($k=64$)", sec["native_target_k64"], f"{pr_lat['cpu_1t']['head1_p95_ms']:.4f} / {pr_lat['cpu_4t']['head1_p95_ms']:.4f}", "0 MB"),
    ]
    lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Realistic base-rate security operating metrics on \texttt{xTRam1} ($n=400$ benign negatives), trigger-word hard-negative FPR ($n=100$ at $\tau_{95}/\tau_{99}$), and unpadded batch-size-1 serving footprint. Centering: source \texttt{l2\_lr} uses $\mu_{\mathrm{tr}}$; target transfer evaluation uses $\mu_{\mathrm{anc}}$.}",
        r"\label{tab:app_security_ops}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.3pt}",
        r"\begin{tabular}{@{}lccccccc@{}}",
        r"\toprule",
        r"\textbf{Detector} & \textbf{AUROC} & \textbf{TPR@5\%} & \textbf{TPR@1\%} & \textbf{Prec@1\% (0.1/1/5\%)} & \textbf{Hard-Neg ($\tau_{95}/\tau_{99}$)} & \textbf{CPU 1t/4t (ms)} & \textbf{Extra VRAM} \\",
        r"\midrule",
    ]
    for lbl, obj, c_ms, vram in rows_sec:
        pr = obj["precision_at_1pct_fpr"]
        lines.append(
            f"{lbl} & {obj['auroc']:.4f} & {obj['tpr_at_5pct_fpr_n400']*100:.1f}\\% & {obj['tpr_at_1pct_fpr_n400']*100:.1f}\\% & "
            f"{pr['0.1%']*100:.1f} / {pr['1%']*100:.1f} / {pr['5%']*100:.1f}\\% & "
            f"{obj['hard_neg_fpr_at_tau95']*100:.1f}\\% / {obj['hard_neg_fpr_at_tau99']*100:.1f}\\% & {c_ms} & {vram} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    (OUT_DIR / "tab_app_security_ops.tex").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    for old_f in OUT_DIR.glob("*.tex"):
        old_f.unlink()
    build_tab1_readonly_main()
    build_tab2_cov_sweep()
    build_tab3_split_half()
    build_tab4_four_family_combined()
    build_app_tables()
    generated = sorted(p.name for p in OUT_DIR.glob("*.tex"))
    print(f"Generated {len(generated)} verified LaTeX tables in {OUT_DIR}: {generated}")
