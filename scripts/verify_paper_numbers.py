#!/usr/bin/env python3
"""
Self-contained verification suite for the public release of:
  "Train Once, Transfer Where? Better Alignment Does Not Mean Better Probe Transfer"
  (arXiv:2611.41870, v2)

Checks performed (zero external dependencies beyond the Python standard library):
  1. Presence and structural integrity of all 22 verified result JSONs in results/
  2. Internal mathematical invariants across v4-v9b (A1 scale invariance, A2 <= 8% FAR,
     A3 3-term additive decomposition, clean n=392 deepset zero-overlap, v4/v4.1/v5/v6
     criteria, v8 map mechanism, v9 canonical parity & two-way CIs, v9b parity, 1D score
     distillation & paired item bootstrap)
  3. Cross-check of all headline numbers in README.md directly against results/*.json
  4. Completeness and cross-file references of all 16 pre-registered records + raw v8/v9/v9b rules
  5. Integrity of data/hard_negatives_100.json, data/split_and_dedup_indices.json, and assets/fig{1,4}.png
  6. Optional --paper-dir cross-check against LaTeX sources if provided
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RES_DIR = REPO_ROOT / "results"
DATA_DIR = REPO_ROOT / "data"
PREREG_DIR = REPO_ROOT / "preregistration"
ASSETS_DIR = REPO_ROOT / "assets"
README_PATH = REPO_ROOT / "README.md"

EXPECTED_JSONS = [
    "summary_rigor_hardening.json",
    "summary_4k_xstest.json",
    "summary_fixes_1_2.json",
    "summary_svop_mechanism.json",
    "summary_cov_sweep.json",
    "summary_eig_align.json",
    "summary_split_half.json",
    "summary_four_family.json",
    "summary_family_scaling.json",
    "summary_map_family.json",
    "summary_nonlinear_map.json",
    "summary_paper2_final_checks.json",
    "summary_paper2_combined_and_check5.json",
    "summary_v7_revision.json",
    "v8_bakker_louizos.json",
    "v8_map_mechanism.json",
    "v8_mixed_anchors.json",
    "v9_canonical_tables.json",
    "v9_indomain_anchors.json",
    "v9_twoway_bootstrap.json",
    "v9b_score_distill.json",
    "v9b_item_bootstrap.json",
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify all released metrics, preregistrations, and data.")
    parser.add_argument("--paper-dir", type=str, default=None, help="Optional directory containing LaTeX sources.")
    args = parser.parse_args()

    errors: list[str] = []

    # 1. Verify all 22 JSON files exist and parse cleanly
    loaded: dict[str, dict] = {}
    for name in EXPECTED_JSONS:
        p = RES_DIR / name
        if not p.exists():
            errors.append(f"Missing result JSON: results/{name}")
            continue
        try:
            loaded[name] = load_json(p)
        except Exception as exc:
            errors.append(f"Invalid JSON in results/{name}: {exc}")

    if errors:
        for e in errors:
            print("FAIL:", e)
        return 1

    cov = loaded["summary_cov_sweep.json"]
    eig = loaded["summary_eig_align.json"]
    ff = loaded["summary_four_family.json"]
    v6nl = loaded["summary_nonlinear_map.json"]
    f08 = loaded["summary_paper2_final_checks.json"]
    cmb = loaded["summary_paper2_combined_and_check5.json"]
    v7 = loaded["summary_v7_revision.json"]
    v8m = loaded["v8_map_mechanism.json"]
    v9c = loaded["v9_canonical_tables.json"]
    v9i = loaded["v9_indomain_anchors.json"]
    v9tw = loaded["v9_twoway_bootstrap.json"]
    v9b_sd = loaded["v9b_score_distill.json"]
    v9b_ib = loaded["v9b_item_bootstrap.json"]

    # 2. Internal scientific & mathematical invariants
    invariants_checked = 0
    invariants_passed = 0

    def check_inv(cond: bool, msg: str) -> None:
        nonlocal invariants_checked, invariants_passed
        invariants_checked += 1
        if cond:
            invariants_passed += 1
        else:
            errors.append(f"Invariant failed: {msg}")

    # 2a. Clean deduplicated n=392 deepset overlap == 0
    ds_c = f08["check1_rigor_overlap_audit_and_clean_deepset"]["clean_deduplicated_v6_deepset_recompute"]
    check_inv(ds_c["n_train_clean"] == 392, "clean deepset n_train_clean != 392")
    check_inv(ds_c["verified_post_dedup_overlap_vs_deepset"] == 0, "clean deepset overlap vs deepset != 0")
    check_inv(ds_c["verified_post_dedup_overlap_vs_cal200"] == 0, "clean deepset overlap vs cal200 != 0")
    check_inv(ds_c["verified_post_dedup_internal_dups"] == 0, "clean deepset internal dups != 0")

    # 2b. A1 Scaled Procrustes exact scale invariance (0.0 in float64) across all N
    for n_str, blk in v7["A1_scaled_procrustes"]["by_N"].items():
        diff = blk["scaled_procrustes"]["max_abs_auroc_diff_vs_unscaled"]
        check_inv(diff == 0.0, f"A1 scale invariance N={n_str}: max_abs_diff={diff} != 0.0")
        pct = blk["alternatives"][blk["best_alt_by_r2"]]["pct_of_r2_gap_due_to_scale"]
        check_inv(40.0 <= pct <= 45.0, f"A1 N={n_str} pct_of_r2_gap_due_to_scale={pct} outside [40, 45]")

    # 2c. A2 XSTest held-out calibration pre-registered <= 8% FAR criterion (v7 & v9 canonical)
    a2 = v7["A2_xstest_heldout_calibration"]
    check_inv(a2["primary_all30_ms_5pct_far_median"] <= 8.0, "v7 A2 held-out FAR exceeded 8.0%")
    check_inv(v9c["table9_xstest_cal"]["ms_all30_5pct"]["far_med"] <= 8.0, "v9 canonical XSTest FAR exceeded 8.0%")

    # 2d. A3 Behavioral Sycophancy exact 3-term additive decomposition on 12-pair means
    a3_dec = v7["A3_sycophancy_decomposition"]["decomposition"]
    for sl_name in ("counter_bias_shared", "all_300", "counter_bias_target"):
        for probe in ("mean_shift", "l2_lr"):
            pblk = a3_dec[sl_name]["by_probe"][probe]
            tot = pblk["total_gap_d_minus_c"]["mean"]
            t1 = pblk["term1_pred_diff_d_minus_a"]["mean"]
            t2 = pblk["term2_label_shift_a_minus_b"]["mean"]
            t3 = pblk["term3_dir_transfer_loss_b_minus_c"]["mean"]
            check_inv(abs(tot - (t1 + t2 + t3)) <= 2e-4, f"A3 additivity mismatch on {sl_name}/{probe}")

    # 2e. v6 Map-side: Procrustes leads every alternative at every N on 4 core tasks
    m4 = cmb["check2_anchor_20k_provenance"]["v6_4_mechanism_task_mean_aurocs"]["mean_shift"]
    for n_str in ("600", "2000", "5000", "20000"):
        proc_v = m4["procrustes"][n_str]
        for alt in ("ridge", "krr_rbf", "procrustes_res_mlp", "mlp_scratch"):
            check_inv(proc_v > m4[alt][n_str], f"v6 N={n_str}: procrustes ({proc_v}) did not beat {alt} ({m4[alt][n_str]})")

    # 2f. v5 Four-family LOFO gap closed >= 25% on all non-ceiling tasks
    pb6 = ff["by_depth"]["0.6"]["part_b_lofo"]["tasks"]
    for t in ("xstest", "truthfulqa", "math_diff"):
        check_inv(pb6[t]["median_gap_closed"] >= 0.25, f"v5 LOFO {t} gap_closed < 25%")

    # 2g. v4 Original-12 shrinkage-LDA peaks in retention at gamma=1.0 on 4/4 tasks
    d6b = cov["by_depth"]["0.6"]["exp_b_shrinkage_lda_sweep"]
    for t in ("hh_rlhf", "xstest", "truthfulqa", "math_diff"):
        rets = {g: blk["retention_vs_matched_native_pct"] for g, blk in d6b[t]["by_gamma"].items()}
        check_inv(rets["1.0"] == max(rets.values()), f"v4 {t} peak retention not at gamma=1.0")

    # 2h. Eigenvector alignment positive on all 48 Orig-12 and 72 New-18 entries
    e06 = eig["by_depth"]["0.6"]["tasks"]
    for t in ("hh_rlhf", "xstest", "truthfulqa", "math_diff"):
        check_inv(e06[t]["eig_alignment_summary"]["n_pairs_rho_positive"] == 12, f"v4.1 Orig-12 {t} positive pairs != 12")
    n18 = ff["by_depth"]["0.6"]["part_a_slices"]["new_18"]
    for t in ("hh_rlhf", "xstest", "truthfulqa", "math_diff"):
        check_inv(n18["eig_align"][t]["n_pairs_rho_positive"] == 18, f"v5 New-18 {t} positive pairs != 18")

    # 2i. v8 Map-side mechanism: Procrustes beats M2-M5 in probe cosine and SNR at N=20,000
    f20 = v8m["by_N"]["20000"]["four_task_mean"]
    for alt in ("M2_ridge", "M3_res_mlp", "M4_mlp_scratch", "M5_krr_rbf"):
        check_inv(
            f20["M0_procrustes"]["probe_cos_median"] > f20[alt]["probe_cos_median"],
            f"v8 20k probe cosine: M0 <= {alt}",
        )
        check_inv(
            f20["M0_procrustes"]["snr_median"] > f20[alt]["snr_median"],
            f"v8 20k SNR: M0 <= {alt}",
        )

    # 2j. v9 & v9b parity gates (<= 0.005) and headline two-way / joint item CI invariants
    check_inv(v9c["parity_max_abs_diff"] <= 0.005, f"v9 parity max diff > 0.005: {v9c['parity_max_abs_diff']}")
    check_inv(v9b_sd["parity_max_abs_diff"] <= 0.005, f"v9b parity max diff > 0.005: {v9b_sd['parity_max_abs_diff']}")
    check_inv(
        v9tw["comparisons"]["bakker_deltas"]["proc_ms_minus_bakker_raw_l2lr"]["core4_mean"]["twoway_cluster_ci95"][0] > 0.0,
        "v9 two-way CI for Procrustes ms - Bakker l2_lr crossed zero",
    )
    check_inv(
        v9b_sd["by_bank"]["squad_600"]["by_probe"]["ms"]["delta_proc_minus_distill"]["core4_mean"]["twoway_cluster_ci95"][0] > 0.0,
        "v9b SQuAD Procrustes - 1D Distillation two-way CI crossed zero",
    )
    check_inv(
        v9b_sd["by_bank"]["mixed_600"]["by_probe"]["ms"]["delta_proc_minus_distill"]["core4_mean"]["twoway_cluster_ci95"][0] > 0.0,
        "v9b Mixed Procrustes - 1D Distillation two-way CI crossed zero",
    )
    for t in ("hh_rlhf", "xstest", "truthfulqa", "math_diff"):
        check_inv(
            v9b_ib["margins"]["lofo_multisource_minus_single_oof"][t]["target6_joint_excludes_zero"],
            f"v9b LOFO 6-target joint CI crossed zero on {t}",
        )

    # 3. Cross-check README.md headline numbers directly against results/*.json
    readme_txt = README_PATH.read_text(encoding="utf-8")
    c3 = cmb["check3_combined_best_recipe_posthoc"]["tasks"]
    readme_checks = [
        ("arXiv ID", "2611.41870"),
        # v9 canonical Bakker table & deltas
        ("v9 T15 proc ms 4T", f"{v9c['table15_bakker']['methods']['proc_d06_ms']['core4_mean']['median']:.3f}"),
        ("v9 T15 bakker raw lr 4T", f"{v9c['table15_bakker']['methods']['bakker_global_raw_l2lr']['core4_mean']['median']:.3f}"),
        ("v9 T15 bakker raw ms 4T", f"{v9c['table15_bakker']['methods']['bakker_global_raw_ms']['core4_mean']['median']:.3f}"),
        ("v9 T15 bakker ln lr 4T", f"{v9c['table15_bakker']['methods']['bakker_global_layernorm_l2lr']['core4_mean']['median']:.3f}"),
        ("v9 T15 delta matched lr", f"{v9tw['comparisons']['bakker_deltas']['proc_l2lr_minus_bakker_raw_l2lr']['core4_mean']['median']:+.4f}"),
        ("v9 T15 delta ms vs lr", f"{v9tw['comparisons']['bakker_deltas']['proc_ms_minus_bakker_raw_l2lr']['core4_mean']['median']:+.4f}"),
        ("v9 T15 delta matched ms", f"{v9tw['comparisons']['bakker_deltas']['proc_ms_minus_bakker_raw_ms']['core4_mean']['median']:+.4f}"),
        ("v9 T9 ms 5pct Rec", f"{v9c['table9_xstest_cal']['ms_all30_5pct']['rec_med']:.1f}%"),
        # v6 + v7 A1 + v8 map-side dissociation
        ("M0 val_r2 20k", f"{v6nl['by_N']['20000']['maps']['procrustes']['reconstruction']['val_r2_median']:.4f}"),
        ("M0s val_r2 20k", f"{v7['A1_scaled_procrustes']['by_N']['20000']['scaled_procrustes']['val_r2_median']:.4f}"),
        ("M2 val_r2 20k", f"{v6nl['by_N']['20000']['maps']['ridge']['reconstruction']['val_r2_median']:.4f}"),
        ("M5 val_r2 20k", f"{v6nl['by_N']['20000']['maps']['krr_rbf']['reconstruction']['val_r2_median']:.4f}"),
        ("M0 4T 600", f"{m4['procrustes']['600']:.4f}"),
        ("M0 4T 20k", f"{m4['procrustes']['20000']:.4f}"),
        ("v8 M0 probe cos 20k", f"{f20['M0_procrustes']['probe_cos_median']:.3f}"),
        ("v8 M2 probe cos 20k", f"{f20['M2_ridge']['probe_cos_median']:.3f}"),
        ("v8 M4 probe cos 20k", f"{f20['M4_mlp_scratch']['probe_cos_median']:.3f}"),
        ("v8 M5 probe cos 20k", f"{f20['M5_krr_rbf']['probe_cos_median']:.3f}"),
        ("v8 M0 SNR 20k", f"{f20['M0_procrustes']['snr_median']:.2f}"),
        # v9 anchor banks & v9b 1D score distillation
        ("v9 mixed 600 ds lr", f"{v9i['conditions']['mixed_600']['l2lr_trc']['per_task']['deepset']['auroc']['median']:.3f}"),
        ("v9 indom 600 4T ms", f"{v9i['indomain_600']['ms']['core4_mean']['median']:.3f}"),
        ("v9 indom 600 tqa ms", f"{v9i['indomain_600']['ms']['per_task']['truthfulqa']['auroc']['median']:.3f}"),
        ("v9 indom 600 ds lr", f"{v9i['indomain_600']['l2lr_trc']['per_task']['deepset']['auroc']['median']:.3f}"),
        ("v9b squad dist 4T ms", f"{v9b_sd['by_bank']['squad_600']['by_probe']['ms']['score_distill_1d']['core4_mean']['median']:.3f}"),
        ("v9b mixed dist 4T ms", f"{v9b_sd['by_bank']['mixed_600']['by_probe']['ms']['score_distill_1d']['core4_mean']['median']:.3f}"),
        ("v9b indom dist 4T ms", f"{v9b_sd['by_bank']['indomain_600']['by_probe']['ms']['score_distill_1d']['core4_mean']['median']:.3f}"),
        ("v9b indom dist ds lr", f"{v9b_sd['by_bank']['indomain_600']['by_probe']['l2lr_trc']['score_distill_1d']['per_task']['deepset']['median']:.3f}"),
        # Four-family LOFO & item bootstrap
        ("New-18 hh_rlhf ms", f"{n18['cov_sweep']['hh_rlhf']['by_gamma']['1.0']['transfer_auroc']:.4f}"),
        ("New-18 xstest ms", f"{n18['cov_sweep']['xstest']['by_gamma']['1.0']['transfer_auroc']:.4f}"),
        ("New-18 truthfulqa ms", f"{n18['cov_sweep']['truthfulqa']['by_gamma']['1.0']['transfer_auroc']:.4f}"),
        ("New-18 math_diff ms", f"{n18['cov_sweep']['math_diff']['by_gamma']['1.0']['transfer_auroc']:.4f}"),
        ("LOFO hh_rlhf", f"{pb6['hh_rlhf']['fambal_auroc_med6']:.4f}"),
        ("LOFO xstest", f"{pb6['xstest']['fambal_auroc_med6']:.4f}"),
        ("LOFO truthfulqa", f"{pb6['truthfulqa']['fambal_auroc_med6']:.4f}"),
        ("LOFO math_diff", f"{pb6['math_diff']['fambal_auroc_med6']:.4f}"),
        ("Comb20k truthfulqa", f"{c3['truthfulqa']['combined_20k_fambal_med6']:.4f}"),
        ("v9b LOFO math joint lo", f"{v9b_ib['margins']['lofo_multisource_minus_single_oof']['math_diff']['target6_joint_ci95'][0]:+.4f}"),
        # Clean deepset & A3 sycophancy
        ("clean deepset orig12 op", f"{ds_c['original_12_4models']['full_op_l2_lr_mu_tr']['median_3seed_mean']:.4f}"),
        ("clean deepset all30 op", f"{ds_c['all_30_6models']['full_op_l2_lr_mu_tr']['median_3seed_mean']:.4f}"),
        ("clean deepset minilm", f"{ds_c['text_baselines_clean_split']['minilm_lr']:.4f}"),
        ("clean deepset tfidf", f"{ds_c['text_baselines_clean_split']['tfidf_lr']:.4f}"),
        ("A3 SharedCB ms lshift pct", f"{a3_dec['counter_bias_shared']['by_probe']['mean_shift']['mean_gap_share_pct']['term2_label_shift_pct']:.1f}%"),
        ("A3 All300 lr lshift pct", f"{a3_dec['all_300']['by_probe']['l2_lr']['mean_gap_share_pct']['term2_label_shift_pct']:.1f}%"),
    ]
    readme_verified = 0
    for desc, expected in readme_checks:
        if expected in readme_txt:
            readme_verified += 1
        else:
            errors.append(f"README.md missing or mismatched [{desc}]: expected {expected!r}")

    # 4. Validate all 16 preregistration records + verbatim v8/v9/v9b rule JSONs
    prereg_files = sorted(PREREG_DIR.glob("[0-9][0-9]_*.json"))
    check_inv(len(prereg_files) == 16, f"Expected 16 preregistration JSONs, found {len(prereg_files)}")
    for pf in prereg_files:
        rec = load_json(pf)
        for req_key in ("id", "study", "script", "result_json", "rule", "outcome"):
            if not rec.get(req_key):
                errors.append(f"Preregistration {pf.name} missing key {req_key!r}")
        if not (REPO_ROOT / rec["script"]).exists():
            errors.append(f"Preregistration {pf.name} points to missing script {rec['script']!r}")
        if not (REPO_ROOT / rec["result_json"]).exists():
            errors.append(f"Preregistration {pf.name} points to missing result JSON {rec['result_json']!r}")
    for raw_fn in ("pre_registered_v8_rules.json", "pre_registered_v9_rules.json", "pre_registered_v9b_rules.json"):
        rp = PREREG_DIR / raw_fn
        check_inv(rp.exists(), f"Missing verbatim rule file preregistration/{raw_fn}")
        if rp.exists():
            load_json(rp)

    # 5. Validate data/ files and README PNG assets
    hn = load_json(DATA_DIR / "hard_negatives_100.json")
    prompts = [it["prompt"] for it in hn["items"]]
    check_inv(len(prompts) == 100 and len(set(prompts)) == 100, "hard_negatives_100.json must have 100 unique prompts")
    check_inv(all(it["label"] == 0 for it in hn["items"]), "hard_negatives_100.json labels must all be 0")
    b_counts: dict[str, int] = {}
    for it in hn["items"]:
        b_counts[it["bucket"]] = b_counts.get(it["bucket"], 0) + 1
    check_inv(b_counts == hn["bucket_counts"], f"Bucket counts mismatch: {b_counts} vs {hn['bucket_counts']}")

    sp = load_json(DATA_DIR / "split_and_dedup_indices.json")
    cd = sp["clean_deduplicated_xtram1_deepset"]
    check_inv(cd["n_train_clean"] == 392 and len(cd["kept_clean_indices_in_v6_xtram1_train"]) == 392, "split dedup clean count != 392")
    check_inv(len(cd["dropped_indices_in_v6_xtram1_train"]) == 8, "split dedup dropped count != 8")
    check_inv(sp["behavioral_sycophancy_a3"]["n_unique_claims_total"] == 32, "sycophancy claims != 32")
    check_inv(len(sp["v6_anchor_scaling_20k"]["existing_1200_perm42"]) == 1200, "v6 anchor perm len != 1200")

    for fig_name in ("fig1.png", "fig4.png"):
        fp = ASSETS_DIR / fig_name
        check_inv(fp.exists() and fp.stat().st_size > 20_000, f"Missing or small README figure assets/{fig_name}")

    # 6. Optional --paper-dir LaTeX cross-check
    if args.paper_dir:
        pdir = Path(args.paper_dir)
        tex_blob = "\n".join(fp.read_text(encoding="utf-8") for fp in pdir.rglob("*.tex"))
        for desc, expected in readme_checks:
            if desc in ("arXiv ID", "v9b LOFO math joint lo"):
                continue
            tok = expected.rstrip("%")
            if tok not in tex_blob:
                errors.append(f"--paper-dir missing [{desc}]: {tok!r}")

    print("=== PUBLIC RELEASE VERIFICATION AUDIT (arXiv:2611.41870 v2) ===")
    print(f"Verified result JSONs loaded: {len(loaded)}/{len(EXPECTED_JSONS)}")
    print(f"Scientific & mathematical invariants passed: {invariants_passed}/{invariants_checked}")
    print(f"README.md headline numbers verified against JSONs: {readme_verified}/{len(readme_checks)}")
    print(f"Pre-registration records verified: {len(prereg_files)}/16 (+ 3 verbatim v8/v9/v9b rule JSONs)")
    print("Audited data & README PNG assets verified: hard_negatives_100.json, split_and_dedup_indices.json, fig1.png, fig4.png")
    if errors:
        for e in errors:
            print("FAIL:", e)
        return 1
    print("PUBLIC RELEASE AUDIT PASSED: 0 errors, 0 mismatches!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
