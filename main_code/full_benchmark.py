#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
full_benchmark.py — Unified Benchmark Orchestrator
====================================================

Runs every configuration of our method behind the reported results, on 2 datasets:

Arms:
  1) ours_info_sharing        Ours (DBSCAN OSR score, w/ Information Sharing)
  2) ours_no_info_sharing     Ours (Entropy OSR score, w/o Information Sharing)
  3) ours_dbscan_no_sharing   Ours (DBSCAN OSR score, w/o Information Sharing)  } 2x2 factorial
  4) ours_entropy_sharing     Ours (Entropy OSR score, w/ Information Sharing)  } cross arms
  5) ours_info_sharing_tuned  Ours (Information Sharing, tuned 8-tier schedule) [LoRa only]

Datasets:
  - LoRa  (30 backbone, 10 enroll, 5 rogue)
  - WiSig (50 backbone, 10 enroll, 7 rogue)

Plans (selected by environment variables):
  default          full point + NCD rogue sweep 1..numRogues + enrollment sweep 1..10
  BENCH_AWGN=1     AWGN robustness sweep (WiSig, full point, 8 SNRs x 5 noise repeats)
  BENCH_SEEDS=1    seed-repeat sweep (WiSig, full point, 5 seeds)
  BENCH_ONLY_ALGO / BENCH_ONLY_DATASET / BENCH_ONLY_TAG filter the plan;
  BENCH_FORCE=1 re-runs experiments whose results already exist.

All results consolidated into a master CSV + Markdown report.
"""

import os
import sys
import json
import subprocess
import csv
import time
import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Repo-relative; override the results location via RFFI_BENCH_RESULTS.
MAIN_CODE    = os.path.dirname(os.path.abspath(__file__))
PYTHON       = sys.executable
RESULTS_DIR  = os.environ.get("RFFI_BENCH_RESULTS",
                              os.path.join(os.path.dirname(MAIN_CODE), "benchmark_results"))
MASTER_CSV   = os.path.join(RESULTS_DIR, "benchmark_master.csv")
REPORT_MD    = os.path.join(RESULTS_DIR, "benchmark_report.md")
MANIFEST     = os.path.join(RESULTS_DIR, "run_manifest.jsonl")

os.makedirs(RESULTS_DIR, exist_ok=True)


# ---------------------------------------------------------------------------
# Dataset Definitions
# ---------------------------------------------------------------------------
DATASETS = {
    "LoRa": {
        "num_backbone": 30,
        "num_enroll": 10,
        "num_rogue": 5,
        "enrollment_sweep": list(range(1, 11)),   # 1..10
        "rogue_sweep": list(range(1, 6)),          # 1..5
    },
    "WiSig": {
        "num_backbone": 50,
        "num_enroll": 10,
        "num_rogue": 7,
        "enrollment_sweep": list(range(1, 11)),   # 1..10
        "rogue_sweep": list(range(1, 8)),          # 1..7
    },
}

# ---------------------------------------------------------------------------
# Algorithm Definitions
# ---------------------------------------------------------------------------
ALGORITHMS = {
    "ours_info_sharing": {
        "display_name": "Ours (w/ Info Sharing)",
        "supports_ncd": True,
        "supports_post_aug": True,
        "scripts": {
            "LoRa":  os.path.join(MAIN_CODE, "gcd_vqvae_lora.py"),
            "WiSig": os.path.join(MAIN_CODE, "gcd_vqvae.py"),
        },
        "base_overrides": {
            "LoRa": {
                "use_shared_projection": False,
                "osr_method": "dbscan",
                "use_osr_weighted_hdbscan": True,
                "osr_hdbscan_inflation_factor": 1.5,
                "osr_hdbscan_inflate_min_samples": True,
                "osr_tier_pcts": [20, 50, 80],
                "osr_tier_copies": [1, 3, 5, 10],
                "run_osr_post_aug": True,
            },
            "WiSig": {
                "use_shared_projection": False,
                "osr_method": "dbscan",
                "use_osr_weighted_hdbscan": True,
                "osr_hdbscan_inflation_factor": 1.3,
                "osr_hdbscan_inflate_min_samples": False,
                "osr_tier_pcts": [20, 50, 80],
                "osr_tier_copies": [1, 3, 5, 10],
                "run_osr_post_aug": True,
                "tx_rog": 7,
            },
        },
    },
    "ours_no_info_sharing": {
        "display_name": "Ours (w/o Info Sharing, Entropy)",
        "supports_ncd": True,
        "supports_post_aug": True,
        "scripts": {
            "LoRa":  os.path.join(MAIN_CODE, "gcd_vqvae_lora.py"),
            "WiSig": os.path.join(MAIN_CODE, "gcd_vqvae.py"),
        },
        "base_overrides": {
            "LoRa": {
                "use_shared_projection": False,
                "osr_method": "entropy",
                "dbscan_mode": "entropy",
                "dbscan_standardize": False,
                "use_osr_weighted_hdbscan": False,
                "run_osr_post_aug": True,
            },
            "WiSig": {
                "use_shared_projection": False,
                "osr_method": "entropy",
                "dbscan_mode": "entropy",
                "dbscan_standardize": False,
                "use_osr_weighted_hdbscan": False,
                "run_osr_post_aug": True,
                "tx_rog": 7,
            },
        },
    },
    # ---------------------------------------------------------------------
    # Factorial cross arms.
    #
    # "Information sharing" is use_osr_weighted_hdbscan (OSR scores tiered-replicated
    # into the NCD stage). The original two arms changed BOTH that flag and the OSR
    # score at once, so their difference could not be attributed to either factor.
    # These two arms complete the 2x2:
    #
    #                      | sharing ON            | sharing OFF
    #   dbscan/latent      | ours_info_sharing     | ours_dbscan_no_sharing
    #   entropy            | ours_entropy_sharing  | ours_no_info_sharing
    #
    # Tier/inflation hyperparameters in the two sharing-ON cells are identical per
    # dataset, so the only difference across a row is the OSR score, and the only
    # difference down a column is information sharing.
    # ---------------------------------------------------------------------
    "ours_dbscan_no_sharing": {
        "display_name": "Ours (DBSCAN, No Info Sharing)",
        "supports_ncd": True,
        "supports_post_aug": True,
        "scripts": {
            "LoRa":  os.path.join(MAIN_CODE, "gcd_vqvae_lora.py"),
            "WiSig": os.path.join(MAIN_CODE, "gcd_vqvae.py"),
        },
        "base_overrides": {
            "LoRa": {
                "use_shared_projection": False,
                "osr_method": "dbscan",
                "dbscan_mode": "latent",
                "dbscan_standardize": False,
                "use_osr_weighted_hdbscan": False,
                "run_osr_post_aug": True,
            },
            "WiSig": {
                "use_shared_projection": False,
                "osr_method": "dbscan",
                "dbscan_mode": "latent",
                "dbscan_standardize": False,
                "use_osr_weighted_hdbscan": False,
                "run_osr_post_aug": True,
            },
        },
    },
    "ours_entropy_sharing": {
        "display_name": "Ours (Entropy, Info Sharing)",
        "supports_ncd": True,
        # NOTE: run_osr_post_aug is set but silently skipped for entropy -- it is gated
        # on osr_method == "dbscan" (gcd_vqvae.py:2498 / gcd_vqvae_lora.py:2268), same
        # as for ours_no_info_sharing. Kept True for config parity.
        "supports_post_aug": True,
        "scripts": {
            "LoRa":  os.path.join(MAIN_CODE, "gcd_vqvae_lora.py"),
            "WiSig": os.path.join(MAIN_CODE, "gcd_vqvae.py"),
        },
        "base_overrides": {
            # Tier/inflation values match ours_info_sharing exactly for the same
            # dataset, so OSR score is the only difference from that arm.
            "LoRa": {
                "use_shared_projection": False,
                "osr_method": "entropy",
                "use_osr_weighted_hdbscan": True,
                "osr_hdbscan_inflation_factor": 1.5,
                "osr_hdbscan_inflate_min_samples": True,
                "osr_tier_pcts": [20, 50, 80],
                "osr_tier_copies": [1, 3, 5, 10],
                "run_osr_post_aug": True,
            },
            "WiSig": {
                "use_shared_projection": False,
                "osr_method": "entropy",
                "use_osr_weighted_hdbscan": True,
                "osr_hdbscan_inflation_factor": 1.3,
                "osr_hdbscan_inflate_min_samples": False,
                "osr_tier_pcts": [20, 50, 80],
                "osr_tier_copies": [1, 3, 5, 10],
                "run_osr_post_aug": True,
            },
        },
    },
    # ---------------------------------------------------------------------
    # Tuned information-sharing arm — LoRa only.
    #
    # Config selected by the LoRa OSR-weighted HDBSCAN ablation (phases 1-2,
    # ablation_study/walkthrough_phase1_lora.md), run `l4_tiers_8`: an 8-tier structure
    # with NO inflation. At the full LoRa point it beats the production info-sharing
    # config on rogue mapping 92.8% vs 81.8%, purity 0.983 vs 0.877 and ARI 0.732 vs
    # 0.698, for -0.4pp closed-set.
    #
    # Selection integrity: ranking on ROGUE_DISC picks the same winner, and across 57
    # ablation runs r(disc,test)=0.9926 with mean |disc-test|=0.0089 -- so the gain is
    # not an artifact of selecting on the reported metric.
    #
    # This is a SEPARATE arm, not a replacement: the production `ours_info_sharing`
    # rows stay intact so the retune is auditable side by side.
    #
    # WiSig deliberately absent -- it tunes to min_cluster_size=10 vs LoRa's 40 (~160
    # predicted-rogue points vs ~490), a different density regime, so this config has
    # no evidence behind it there and must get its own sweep.
    # ---------------------------------------------------------------------
    "ours_info_sharing_tuned": {
        "display_name": "Ours (Info Sharing, Tuned)",
        "supports_ncd": True,
        "supports_post_aug": True,
        "scripts": {
            "LoRa": os.path.join(MAIN_CODE, "gcd_vqvae_lora.py"),
        },
        "base_overrides": {
            "LoRa": {
                "use_shared_projection": False,
                "osr_method": "dbscan",
                "dbscan_mode": "latent",
                "dbscan_standardize": False,
                "use_osr_weighted_hdbscan": True,
                "osr_tier_pcts": [20, 40, 60, 70, 80, 90, 95],
                "osr_tier_copies": [1, 5, 9, 14, 18, 23, 27, 32],
                "osr_hdbscan_inflation_factor": 1.0,
                "osr_hdbscan_inflate_min_samples": False,
                "osr_weight_jitter_std": 1e-5,
                "run_osr_post_aug": True,
            },
        },
    },
}


# ---------------------------------------------------------------------------
# Helper: run a subprocess experiment
# ---------------------------------------------------------------------------
def run_experiment(script_path, overrides, algorithm_key,
                   dataset_name, tag):
    """
    Run a single experiment as a subprocess.

    For gcd_vqvae_lora.py: uses GCD_VQVAE_OVERRIDE env var.
    For gcd_vqvae.py (WiSig): creates a wrapper script that patches CONFIG.

    Returns parsed metrics dict, or empty dict on failure.
    """
    out_tag = f"{tag}_{dataset_name}"
    overrides["tag"] = out_tag
    overrides["save_dir"] = RESULTS_DIR

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    start = time.time()
    print(f"\n{'='*70}")
    print(f"[BENCHMARK] Algorithm={algorithm_key} Dataset={dataset_name} Tag={tag}")
    print(f"[BENCHMARK] Script={script_path}")
    print(f"[BENCHMARK] Overrides: {json.dumps(overrides, default=str)}")
    print(f"{'='*70}")

    # Every early-return must carry algorithm/dataset/tag -- generate_report
    # indexes on them and previously crashed with KeyError on error paths.
    def _fail(status, **extra):
        rec = {
            "algorithm": algorithm_key,
            "dataset": dataset_name,
            "tag": out_tag,
            "status": status,
            "elapsed_s": round(time.time() - start, 1),
        }
        rec.update(extra)
        return rec

    if script_path is None:
        print(f"[SKIP] No script available for {algorithm_key} on {dataset_name}")
        return _fail("skipped", reason="no_script")

    # Check if this experiment already completed successfully.
    # BENCH_FORCE=1 bypasses the skip so a run can be re-executed in place -- used to
    # backfill additively-added metric fields into runs that predate them.
    if os.environ.get("BENCH_FORCE") != "1":
        existing_metrics = _parse_results(out_tag, algorithm_key, dataset_name, 0.0)
        if any(k in existing_metrics and existing_metrics[k] is not None for k in ["osr_auc", "classification_accuracy", "closeset_enroll_acc"]):
            print(f"[SKIP] {out_tag} already completed successfully. Reusing existing results.")
            return existing_metrics

    # --- Dispatch based on algorithm/dataset ---
    if "gcd_vqvae_lora" in script_path:
        # LoRa GCD-VQVAE: supports GCD_VQVAE_OVERRIDE env var
        env["GCD_VQVAE_OVERRIDE"] = json.dumps(overrides, default=str)
        cmd = [PYTHON, script_path]

    elif "gcd_vqvae.py" in script_path and "lora" not in script_path.lower():
        # WiSig GCD-VQVAE: no env override, use wrapper
        wrapper = _create_wisig_wrapper(script_path, overrides, out_tag)
        cmd = [PYTHON, wrapper]

    else:
        print(f"[ERROR] Unknown script type: {script_path}")
        return _fail("error", reason="unknown_script")

    # Execute
    log_file = os.path.join(RESULTS_DIR, f"{out_tag}.log")
    
    with open(log_file, "w") as f:
        try:
            # Stream output directly to the log file so we can view it live
            proc = subprocess.run(cmd, env=env, stdout=f, stderr=subprocess.STDOUT, text=True,
                                  cwd=MAIN_CODE, timeout=21600)  # Bumped to 6h timeout just in case
            returncode = proc.returncode
        except subprocess.TimeoutExpired:
            print(f"[ERROR] Process timed out after 21600 seconds. See {log_file}")
            f.write("\n\n[ERROR] subprocess.TimeoutExpired: Process timed out.")
            returncode = -1

    elapsed = time.time() - start

    if returncode != 0:
        print(f"[ERROR] Process returned {returncode}. See {log_file}")
        return _fail("error", returncode=returncode, reason=f"exit_{returncode}")

    # Parse results
    metrics = _parse_results(out_tag, algorithm_key, dataset_name, elapsed)
    return metrics


# ---------------------------------------------------------------------------
# Wrapper generators
# ---------------------------------------------------------------------------
def _create_wisig_wrapper(script_path, overrides, tag):
    """Create a temporary wrapper script to patch CONFIG in gcd_vqvae.py (WiSig)."""
    wrapper_path = os.path.join(RESULTS_DIR, f"_wrapper_{tag}.py")
    override_json = json.dumps(overrides, default=str)

    code = f'''#!/usr/bin/env python3
import sys, os, json
sys.path.insert(0, {repr(MAIN_CODE)})
os.chdir({repr(MAIN_CODE)})

# Patch CONFIG before main() runs
import gcd_vqvae
overrides = json.loads({repr(override_json)})
gcd_vqvae.CONFIG.update(overrides)
gcd_vqvae.main()
'''
    with open(wrapper_path, "w") as f:
        f.write(code)
    return wrapper_path


# ---------------------------------------------------------------------------
# Result parsing
# ---------------------------------------------------------------------------
def _first_not_none(*vals):
    """Return the first value that is not None (fallback chain helper)."""
    for v in vals:
        if v is not None:
            return v
    return None


def _osr_auc_from(osr):
    """
    Extract OSR AUC across the three schemas in use:
      gcd_vqvae / triplet_knn_benchmark -> osr.meta.auc_best / osr.auc_best
      art_lora_pipeline                 -> osr.auc
      liverpool LoRa wrapper            -> osr.roc_auc
    """
    if not isinstance(osr, dict):
        return None
    meta = osr.get("meta", {})
    if not isinstance(meta, dict):
        meta = {}
    return _first_not_none(
        meta.get("auc_best"),
        osr.get("auc_best"),
        osr.get("auc"),
        osr.get("roc_auc"),
    )


def _as_fraction(v):
    """
    Normalise an accuracy to 0..1.

    The arms disagree on scale: gcd_vqvae and the Liverpool LoRa wrapper emit
    fractions, while triplet_knn_benchmark (Liverpool WiSig) and main_full_pipeline
    (ART WiSig) emit percentages. An accuracy can never legitimately exceed 1.0 as a
    fraction, so >1 unambiguously means percent.
    """
    if v is None:
        return None
    v = float(v)
    return v / 100.0 if v > 1.0 else v


def _osr_acc_from(osr):
    """Extract OSR accuracy, deriving it from the confusion matrix when absent."""
    if not isinstance(osr, dict):
        return None
    direct = osr.get("accuracy")
    if direct is not None:
        return _as_fraction(direct)

    conf = osr.get("confusion", {})
    if isinstance(conf, dict):
        if conf.get("acc") is not None:
            return _as_fraction(conf.get("acc"))
        tp = conf.get("TP")
        tn = conf.get("TN")
        fp = conf.get("FP")
        fn = conf.get("FN")
        if None not in (tp, tn, fp, fn):
            total = tp + tn + fp + fn
            if total:
                return (tp + tn) / total

    # art_lora_pipeline keeps tp/fp/tn/fn at the osr level
    tp, tn, fp, fn = osr.get("tp"), osr.get("tn"), osr.get("fp"), osr.get("fn")
    if None not in (tp, tn, fp, fn):
        total = tp + tn + fp + fn
        if total:
            return (tp + tn) / total
    return None


def resolve_out_dir(tag):
    """Resolve an experiment tag to its output directory (scripts append suffixes)."""
    out_dir = os.path.join(RESULTS_DIR, tag)
    if not os.path.isdir(out_dir) and os.path.isdir(RESULTS_DIR):
        matches = [
            os.path.join(RESULTS_DIR, d)
            for d in os.listdir(RESULTS_DIR)
            # require the suffix to start with "_" so enroll1 cannot match enroll10
            if (d == tag or d.startswith(tag + "_"))
            and os.path.isdir(os.path.join(RESULTS_DIR, d))
        ]
        if matches:
            matches.sort(key=lambda x: os.path.getmtime(x), reverse=True)
            out_dir = matches[0]
    return out_dir


def parse_metrics_dir(out_dir, algorithm=None):
    """
    Parse metrics.json / eval_codeword_only.json / ncd_summary.json from one
    result directory into the common schema.

    This is the SINGLE metric-extraction path. extract_results.py calls it too, so
    the CSV and the markdown summary can no longer disagree the way they did when
    each had its own parser.
    """
    result = {}

    # Try to parse metrics.json (gcd_vqvae / liverpool output)
    metrics_path = os.path.join(out_dir, "metrics.json")
    if os.path.isfile(metrics_path):
        with open(metrics_path, "r") as f:
            metrics = json.load(f)

        # Extract OSR metrics (schema differs per algorithm -- see helpers above)
        osr = metrics.get("osr", metrics.get("osr_detection", {}))
        if isinstance(osr, dict):
            result["osr_auc"] = _osr_auc_from(osr)
            result["osr_accuracy"] = _osr_acc_from(osr)
            result["osr_threshold"] = _first_not_none(
                osr.get("threshold"),
                osr.get("threshold_used"),
                (osr.get("meta") or {}).get("thr_roc") if isinstance(osr.get("meta"), dict) else None,
            )
        # ART writes metrics.json twice: once after Stage C (OSR only) and again after
        # Stage E. stage_reached tells the reporting layer which it is looking at, so an
        # OSR-only cell is not reported as if its NCD/closed-set columns were missing.
        result["stage_reached"] = metrics.get("stage_reached")

        # --- OSR confusion counts + class totals ---
        # Schemas differ: gcd_vqvae/liverpool put them under osr.confusion,
        # art_lora_pipeline/main_full_pipeline put them at the osr level.
        if isinstance(osr, dict):
            conf = osr.get("confusion") if isinstance(osr.get("confusion"), dict) else osr
            tp, fp = conf.get("TP", conf.get("tp")), conf.get("FP", conf.get("fp"))
            tn, fn = conf.get("TN", conf.get("tn")), conf.get("FN", conf.get("fn"))
            if None not in (tp, fp, tn, fn):
                result.update({
                    "osr_tp": int(tp), "osr_fp": int(fp),
                    "osr_tn": int(tn), "osr_fn": int(fn),
                    # positives = true rogue, negatives = true legitimate
                    "osr_total_pos": int(tp) + int(fn),
                    "osr_total_neg": int(tn) + int(fp),
                })

        # Liverpool LoRa wrapper writes flat osr_* keys
        if result.get("osr_auc") is None:
            result["osr_auc"] = metrics.get("osr_roc_auc")
        result["osr_eer"] = _first_not_none(
            osr.get("eer") if isinstance(osr, dict) else None,
            metrics.get("osr_eer"),
        )

        # Liverpool WiSig (triplet_knn_benchmark) closed-set + rogue metrics
        clf = metrics.get("classification", {})
        if isinstance(clf, dict) and clf:
            result["closeset_enroll_acc"] = _first_not_none(
                _as_fraction(clf.get("knn_enroll_osr_acc")),
                result.get("closeset_enroll_acc"),
            )
            result["rogue_test_acc"] = _first_not_none(
                _as_fraction(clf.get("rogue_test_tpr")),
                result.get("rogue_test_acc"),
            )
            result["classification_accuracy"] = _as_fraction(clf.get("knn_init_acc"))

        # Extract classification accuracy (Liverpool LoRa) or pre-incremental enrollment accuracy (ART)
        if result.get("classification_accuracy") is None:
            result["classification_accuracy"] = metrics.get("classification_accuracy")
        enroll = metrics.get("enrollment", {})
        if isinstance(enroll, dict):
            pre_val = enroll.get("pre_incremental_acc", enroll.get("pre_incremental_enroll_acc"))
            post_val = enroll.get("post_incremental_acc", enroll.get("post_incremental_enroll_acc"))
            result["delta_enroll_acc"] = enroll.get("delta_enroll_acc")
            if pre_val is not None:
                val_pre = float(pre_val)
                result["pre_incremental_acc"] = val_pre / 100.0 if val_pre > 1.0 else val_pre
            if post_val is not None:
                val_post = float(post_val)
                result["closeset_enroll_acc"] = val_post / 100.0 if val_post > 1.0 else val_post
            elif pre_val is not None and metrics.get("stage_reached") != "C_osr_only":
                # Fall back to the pre-incremental value only when the incremental stage
                # actually ran and simply did not change the accuracy. For an OSR-only
                # cell (Stage D refused the configuration) there is no post-augmentation
                # accuracy at all, and copying the pre value in would invent one -- it
                # was showing 100.0% and winning the "best" bold on cells where the
                # augmentation never happened.
                result["closeset_enroll_acc"] = result["pre_incremental_acc"]

    # Try to parse eval_codeword_only.json
    eval_path = os.path.join(out_dir, "eval_codeword_only.json")
    if os.path.isfile(eval_path):
        with open(eval_path, "r") as f:
            eval_data = json.load(f)

        # Do not let a missing key wipe a value already recovered from metrics.json
        result["closeset_enroll_acc"] = _first_not_none(
            eval_data.get("enroll_osr", {}).get("close_set_acc_post_aug"),
            result.get("closeset_enroll_acc"),
        )
        result["closeset_legit_acc"] = eval_data.get("legit_test", {}).get("acc")
        result["rogue_test_acc"] = _first_not_none(
            eval_data.get("rogue_test", {}).get("acc_mapped"),
            result.get("rogue_test_acc"),
        )
        result["rogue_disc_acc"] = eval_data.get("rogue_disc", {}).get("acc_mapped")

        # --- Where the closed-set accuracy and the rogue mapping went ---
        # `breakdown` is the exact mutually-exclusive partition (counts) added to
        # gcd_vqvae*.py. Runs produced before that change have no breakdown block; the
        # legacy err_* fractions are used as a fallback but do NOT partition cleanly
        # (they can sum above 1), so counts are reported only from `breakdown`.
        enroll_blk = eval_data.get("enroll_osr", {}) or {}
        bd = enroll_blk.get("breakdown") or {}
        if bd:
            result["cs_n"] = bd.get("n")
            result["cs_n_correct"] = bd.get("n_correct")
            result["cs_err_other_legit"] = bd.get("n_err_other_legit")
            result["cs_err_new_class"] = bd.get("n_err_new_class")
            result["cs_err_osr"] = bd.get("n_err_osr_outlier")
            result["cs_err_unassigned"] = bd.get("n_err_unassigned")
            result["cs_breakdown_exact"] = bd.get("partition_ok")

        rt = eval_data.get("rogue_test", {}) or {}
        rbd = rt.get("breakdown") or {}
        if rbd:
            result["rog_n"] = rbd.get("n")
            result["rog_n_correct"] = rbd.get("n_mapped_correct")
            result["rog_err_known"] = rbd.get("n_err_known_legit")
            result["rog_err_other_rogue"] = rbd.get("n_err_other_rogue")
            result["rog_err_unmapped"] = rbd.get("n_err_unmapped")
            result["rog_err_osr"] = rbd.get("n_err_osr_outlier")
            result["rog_breakdown_exact"] = rbd.get("partition_ok")
        elif rt.get("n"):
            # legacy fallback: fractions only, flagged as non-exact
            result["rog_n"] = rt.get("n")
            result["rog_breakdown_exact"] = False

    # Try to parse ncd_summary.json
    ncd_path = os.path.join(out_dir, "ncd_summary.json")
    if os.path.isfile(ncd_path):
        with open(ncd_path, "r") as f:
            ncd = json.load(f)

        result["ncd_n_clusters"] = ncd.get("n_clusters")
        result["ncd_ari"] = ncd.get("ari_true_rogue")
        result["ncd_nmi"] = ncd.get("nmi_true_rogue")
        result["ncd_coverage"] = _first_not_none(
            ncd.get("coverage_non_noise"), ncd.get("coverage")
        )
        result["ncd_weighted_purity"] = ncd.get("weighted_purity")

    # Algorithms that do not implement NCD report it as N/A rather than blank,
    # so the report can distinguish "not applicable" from "missing".
    if algorithm is not None and not ALGORITHMS.get(algorithm, {}).get("supports_ncd", True):
        for k in ("ncd_n_clusters", "ncd_ari", "ncd_nmi",
                  "ncd_coverage", "ncd_weighted_purity"):
            result[k] = None
        result["ncd_status"] = "not_applicable"

    return result


def _parse_results(tag, algorithm, dataset, elapsed):
    """Parse metrics from the output directory of a completed experiment."""
    result = {
        "algorithm": algorithm,
        "dataset": dataset,
        "tag": tag,
        "elapsed_s": round(elapsed, 1),
        "status": "success",
    }
    result.update(parse_metrics_dir(resolve_out_dir(tag), algorithm))
    return result


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------
def generate_report(all_results):
    """Generate Markdown benchmark report from collected results."""
    timestamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    lines = [
        f"# Unified Benchmark Report",
        f"",
        f"**Generated:** {timestamp}",
        f"",
        f"## Summary (Baseline & NCD Rogue Sweeps)",
        f"",
        f"| Algorithm | Dataset | OSR AUC | Enroll Acc | Rogue Test Acc | NCD Clusters | NCD ARI | NCD NMI | Status |",
        f"|---|---|---|---|---|---|---|---|---|",
    ]

    main_results = [r for r in all_results if r.get("phase") != "enrollment_sweep"]
    for r in main_results:
        algo_key = r.get("algorithm", "?")
        algo = ALGORITHMS.get(algo_key, {}).get("display_name", algo_key)
        if r.get("phase") == "ncd_sweep":
            algo = f"{algo} (NCD Rog {r.get('num_rogues')})"
        osr_auc = r.get("osr_auc", "N/A")
        if isinstance(osr_auc, float):
            osr_auc = f"{osr_auc:.4f}"
        enroll = r.get("closeset_enroll_acc")
        enroll_pre = r.get("pre_incremental_acc")
        if enroll_pre is not None and enroll is not None and abs(enroll_pre - enroll) > 1e-4:
            enroll_str = f"{enroll_pre:.1%} -> {enroll:.1%}"
        elif enroll is not None:
            enroll_str = f"{enroll:.1%}"
        else:
            enroll_str = "N/A"
        rog_test = r.get("rogue_test_acc")
        rog_str = f"{rog_test:.1%}" if rog_test is not None else "N/A"
        n_clust = r.get("ncd_n_clusters", "N/A")
        ari = r.get("ncd_ari")
        ari_str = f"{ari:.4f}" if ari is not None else "N/A"
        nmi = r.get("ncd_nmi")
        nmi_str = f"{nmi:.4f}" if nmi is not None else "N/A"
        status = r.get("status", "unknown")

        lines.append(
            f"| {algo} | {r['dataset']} | {osr_auc} | {enroll_str} | {rog_str} | {n_clust} | {ari_str} | {nmi_str} | {status} |"
        )

    enroll_results = [r for r in all_results if r.get("phase") == "enrollment_sweep"]
    if enroll_results:
        lines.extend([
            f"",
            f"---",
            f"",
            f"## Enrollment Size Sweep Results",
            f"",
            f"| Algorithm | Dataset | Enroll Size | OSR AUC | Enroll Acc | Rogue Test Acc | NCD ARI | Status |",
            f"|---|---|---|---|---|---|---|---|",
        ])
        for r in enroll_results:
            algo_key = r.get("algorithm", "?")
            algo = ALGORITHMS.get(algo_key, {}).get("display_name", algo_key)
            osr_auc = r.get("osr_auc", "N/A")
            if isinstance(osr_auc, float):
                osr_auc = f"{osr_auc:.4f}"
            enroll = r.get("closeset_enroll_acc")
            enroll_pre = r.get("pre_incremental_acc")
            if enroll_pre is not None and enroll is not None and abs(enroll_pre - enroll) > 1e-4:
                enroll_str = f"{enroll_pre:.1%} -> {enroll:.1%}"
            elif enroll is not None:
                enroll_str = f"{enroll:.1%}"
            else:
                enroll_str = "N/A"
            rog_test = r.get("rogue_test_acc")
            rog_str = f"{rog_test:.1%}" if rog_test is not None else "N/A"
            ari = r.get("ncd_ari")
            ari_str = f"{ari:.4f}" if ari is not None else "N/A"
            status = r.get("status", "unknown")

            lines.append(
                f"| {algo} | {r['dataset']} | {r.get('num_enroll', 'N/A')} | {osr_auc} | {enroll_str} | {rog_str} | {ari_str} | {status} |"
            )

    lines.append("")
    lines.append("---")
    lines.append("")
    lines.append("## Detailed Results")
    lines.append("")
    lines.append("See individual experiment logs in `benchmark_results/` directory.")
    lines.append("")

    with open(REPORT_MD, "w") as f:
        f.write("\n".join(lines))

    print(f"\n[REPORT] Written to {REPORT_MD}")


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------
def build_overrides(algo_key, dataset_name, point, n, snr=None, repeat=0, seed_idx=None):
    """
    Build the config overrides for one sweep point.

    point: "full" | "ncd_rog" | "enroll"
    n:     rogue count or enrollment size (None for "full")

    "n rogues" / "n enrolled" are expressed as
      tx_rog / ncd_rogue_subset_devices / dev_range_legit (LoRa)
      tx_rog / enrollment_tx                                (WiSig)
    """
    ds_cfg = DATASETS[dataset_name]
    ov = dict(ALGORITHMS[algo_key]["base_overrides"].get(dataset_name, {}))

    # AWGN sweep: always the full point (10 enrolled / 7 rogue), plus the noise target
    # and repeat index. Set before the normal point logic so nothing can re-introduce a
    # device sweep.
    if snr is not None:
        ov["target_snr_db"] = float(snr)
        ov["snr_repeat"] = int(repeat or 0)

    # Seed sweep: re-draw the packet splits and the model init, leaving the device
    # assignment (tx_splits.json) untouched so each seed is a redraw of the same experiment.
    if seed_idx is not None:
        ov["split_seed"] = int(seed_idx)
        ov["rogue_split_seed"] = int(seed_idx)

    n_rog = ds_cfg["num_rogue"] if point != "ncd_rog" else n
    n_enr = ds_cfg["num_enroll"] if point != "enroll" else n

    ov["tx_rog"] = n_rog
    if dataset_name == "LoRa":
        # Applied uniformly for every algorithm and every phase -- the previous
        # version only set these for gcd_vqvae_lora on the full run, so the
        # baseline and the rog{max} sweep point were configured differently.
        ov["ncd_rogue_subset_devices"] = list(range(40, 40 + n_rog))
        ov["dev_range_legit"] = list(range(30, 30 + n_enr))
    else:
        ov["enrollment_tx"] = n_enr
    return ov


# ---------------------------------------------------------------------------
# AWGN robustness sweep (WiSig only, full point only)
# ---------------------------------------------------------------------------
# Measured native SNR: ENROLL 50.88 dB mean / 51.55 median, ROGUE 50.82 / 51.53,
# range 45-55 dB. Every target below noises 100% of samples.
#
# 20/15 anchor the plateau (the prior sweep in osr_outputs_wisig/sweep_snr_* is flat
# from 45 down to 15); the lower four bracket the cliff between 15 and 10 dB.
#
# LoRa is excluded: estimate_snr_spectral uses fs=25e6/bw=20e6 (WiFi), and LoRa's
# bandwidth is recorded nowhere, so a LoRa target SNR would be unlabelled.
SNR_SWEEP = [30, 25, 20, 15, 12, 10, 8, 5]
SNR_REPEATS = 5

# Repeats use a DIFFERENT noise realisation each (seeded on snr+repeat inside
# snr_utils.add_awgn_eval). The VQ-VAE pipelines are deterministic -- 34/34 exact
# reproduction per verify_backfill.py -- so a fixed seed would make every repeat
# identical and every reported std exactly zero.
SNR_ARMS = ["ours_info_sharing", "ours_dbscan_no_sharing", "ours_no_info_sharing"]


# Cheapest and most-independent arms first, so a failure in one arm cannot cost the others.
ARM_ORDER = [
    # Tuned LoRa arm first -- wanted for the paper ahead of the remaining sweeps.
    ("LoRa",  "ours_info_sharing_tuned"),
    ("WiSig", "ours_no_info_sharing"),      # known-good code path, no new code
    ("WiSig", "ours_info_sharing"),
    ("LoRa",  "ours_info_sharing"),
    ("LoRa",  "ours_no_info_sharing"),

    # Factorial cross arms (see ALGORITHMS above). WiSig first -- cheaper per run.
    ("WiSig", "ours_dbscan_no_sharing"),    # isolates info sharing on WiSig
    ("LoRa",  "ours_dbscan_no_sharing"),    # completes the LoRa 2x2
    ("LoRa",  "ours_entropy_sharing"),      # completes the LoRa 2x2
]


# Seed-repeat sweep. The WiSig pipelines are deterministic, so the published summary is a
# single draw per cell -- and at least one arm (Ours, No Info Sharing) turns out to be
# BIMODAL: its clustering either resolves all 7 rogue devices or collapses onto 2, and the
# clean run happened to land on the collapse. Reporting that draw as the arm's result
# overstates the benefit of information sharing.
#
# split_seed drives the packet-level splits and the torch/numpy init; the DEVICE assignment
# comes from tx_splits.json and is deliberately left fixed, so every seed is the same
# experiment (10 enrolled / 7 rogue, same transmitters) with a different data draw.
SEED_REPEATS = 5


def build_seed_plan():
    """
    Seed sweep: WiSig, `full` point, native SNR, one entry per (arm, seed).

    Applied to every arm, not only the bimodal one -- giving one arm error bars while its
    comparators keep a single draw would just move the asymmetry somewhere else.
    """
    only = os.environ.get("BENCH_SEED")
    seeds = [int(only)] if only else list(range(SEED_REPEATS))
    plan = []
    for sd in seeds:
        for algo_key in SNR_ARMS:
            plan.append({
                "algorithm": algo_key,
                "dataset": "WiSig",
                "script": ALGORITHMS[algo_key]["scripts"].get("WiSig"),
                "phase": "seed_sweep",
                "point": "full",
                "n": None,
                "seed_idx": sd,
                "tag": f"{algo_key}_full_seed{sd}",
            })
    return plan


def build_snr_plan():
    """
    AWGN sweep plan: WiSig only, `full` point only (fixed 10 enrolled / 7 rogue),
    one entry per (arm, snr, repeat). No rogue or enrollment sweeps.
    """
    only_snr = os.environ.get("BENCH_SNR")
    only_rep = os.environ.get("BENCH_REPEAT")
    levels = [float(only_snr)] if only_snr else SNR_SWEEP
    reps = [int(only_rep)] if only_rep else list(range(SNR_REPEATS))

    plan = []
    for snr in levels:
        for rep in reps:
            for algo_key in SNR_ARMS:
                snr_tag = f"{snr:g}"
                plan.append({
                    "algorithm": algo_key,
                    "dataset": "WiSig",
                    "script": ALGORITHMS[algo_key]["scripts"].get("WiSig"),
                    "phase": "awgn_sweep",
                    "point": "full",
                    "n": None,
                    "snr": snr,
                    "repeat": rep,
                    "tag": f"{algo_key}_full_snr{snr_tag}_r{rep}",
                })
    return plan


def build_plan():
    """Enumerate every experiment to run, cheapest/most-independent arms first."""
    if os.environ.get("BENCH_AWGN") == "1":
        return build_snr_plan()
    if os.environ.get("BENCH_SEEDS") == "1":
        return build_seed_plan()
    plan = []
    for dataset_name, algo_key in ARM_ORDER:
        ds_cfg = DATASETS[dataset_name]
        script = ALGORITHMS[algo_key]["scripts"].get(dataset_name)

        points = [("full_pipeline", "full", None)]
        points += [("ncd_sweep", "ncd_rog", n) for n in ds_cfg["rogue_sweep"]]
        points += [("enrollment_sweep", "enroll", n) for n in ds_cfg["enrollment_sweep"]]

        for phase, point, n in points:
            suffix = "full" if point == "full" else f"{point}{n}"
            plan.append({
                "algorithm": algo_key,
                "dataset": dataset_name,
                "script": script,
                "phase": phase,
                "point": point,
                "n": n,
                "tag": f"{algo_key}_{suffix}",
            })
    return plan


def _append_manifest(record):
    """Append one result to the resume manifest immediately after it completes."""
    with open(MANIFEST, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


def _write_csv(all_results):
    if not all_results:
        return
    fieldnames = sorted(set().union(*(r.keys() for r in all_results)))
    with open(MASTER_CSV, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(all_results)


def main():
    print(f"{'='*70}")
    print(f"  UNIFIED BENCHMARK ORCHESTRATOR")
    print(f"  Started at {datetime.datetime.now().isoformat()}")
    print(f"{'='*70}")

    only_algo   = os.environ.get("BENCH_ONLY_ALGO")
    only_ds     = os.environ.get("BENCH_ONLY_DATASET")
    only_tag    = os.environ.get("BENCH_ONLY_TAG")

    plan = build_plan()
    if only_algo:
        plan = [p for p in plan if p["algorithm"] == only_algo]
    if only_ds:
        plan = [p for p in plan if p["dataset"] == only_ds]
    if only_tag:
        plan = [p for p in plan if p["tag"] == only_tag]

    print(f"[PLAN] {len(plan)} experiments queued")

    all_results = []
    for i, spec in enumerate(plan, 1):
        print(f"\n[{i}/{len(plan)}] {spec['algorithm']} / {spec['dataset']} / {spec['tag']}")
        try:
            overrides = build_overrides(
                spec["algorithm"], spec["dataset"], spec["point"], spec["n"],
                snr=spec.get("snr"), repeat=spec.get("repeat", 0),
                seed_idx=spec.get("seed_idx"),
            )
            result = run_experiment(
                script_path=spec["script"],
                overrides=overrides,
                algorithm_key=spec["algorithm"],
                dataset_name=spec["dataset"],
                tag=spec["tag"],
            )
        except Exception as exc:
            # One failing experiment must never take the suite down with it --
            # that is how the previous full run lost every WiSig arm.
            import traceback
            traceback.print_exc()
            result = {
                "algorithm": spec["algorithm"],
                "dataset": spec["dataset"],
                "tag": f"{spec['tag']}_{spec['dataset']}",
                "status": "error",
                "reason": f"{type(exc).__name__}: {exc}",
            }

        result["phase"] = spec["phase"]
        if spec.get("snr") is not None:
            result["target_snr_db"] = spec["snr"]
            result["snr_repeat"] = spec.get("repeat", 0)
        if spec["point"] == "ncd_rog":
            result["num_rogues"] = spec["n"]
        elif spec["point"] == "enroll":
            result["num_enroll"] = spec["n"]
        else:
            result["num_rogues"] = DATASETS[spec["dataset"]]["num_rogue"]

        all_results.append(result)
        _append_manifest(result)
        # Rewrite the CSV after every run so a crash never loses collected work.
        _write_csv(all_results)
        generate_report(all_results)

    print(f"\n[CSV] Master results written to {MASTER_CSV}")

    n_ok   = sum(1 for r in all_results if r.get("status") == "success")
    n_err  = sum(1 for r in all_results if r.get("status") == "error")
    n_skip = sum(1 for r in all_results if r.get("status") == "skipped")

    print(f"\n{'='*70}")
    print(f"  BENCHMARK COMPLETE")
    print(f"  Finished at {datetime.datetime.now().isoformat()}")
    print(f"  Total experiments: {len(all_results)}  (ok={n_ok} error={n_err} skipped={n_skip})")
    print(f"{'='*70}")


if __name__ == "__main__":
    main()
