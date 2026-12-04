#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
WiSig VQVAE OSR + NCD + CODEWORD-ONLY CLASSIFICATION (single coupled pipeline)

What this version enforces (per your last messages):
1) Rogue TEST does NOT participate in OSR/NCD/augmentation.
   - OSR+NCD pool = ENROLL_OSR (legit) + ROGUE_DISC (rogue discovery) only.
   - ROGUE_TEST is held out and only used at the end for codeword-only classification evaluation.

2) After codebook augmentation there is NO classifier training.
   - Classifier is used ONLY to assign labels to ORIGINAL codewords (0..P0-1).
   - NEW codewords appended from NCD clusters get labels from DBSCAN clusters.
   - Inference/classification (for enroll + rogue test) is done ONLY by nearest-codeword label.

3) Classification is done ONLY by codewords:
   - Embed sample -> z
   - Find nearest codeword index
   - Output codeword_labels[index]

4) Evaluation for rogue_test:
   - We create a mapping from discovered cluster-labels -> true rogue device id
     using the ROGUE_DISC subset (majority vote per cluster).
   - rogue_test is then evaluated against that mapping.

Notes:
- You can still fine-tune BEFORE augmentation (to adapt encoder/quantizer/classifier on enroll_init),
  but AFTER augmentation we do not train anything.
- OSR method choices remain: dbscan | max | entropy
  (dbscan is most consistent with your pipeline).

Files saved under save_dir/exp_name/
- labels_osr_pool.npy          (0=legit(enroll_osr), 1=rogue(rog_disc))
- scores_<method>_pool.npy
- roc_<method>_pool.png
- metrics.json
- ncd_summary.json
- ncd_clusters.csv
- codebook_augmented.npy
- codeword_labels.npy
- cluster_to_rogue_map.json
- eval_codeword_only.json
"""

import os
import re
import json
import math
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from sklearn.cluster import KMeans
from sklearn.metrics import roc_curve, auc
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score
from sklearn.model_selection import KFold


# ---- WiSig utilities ----
from data_utilities import (
    load_compact_pkl_dataset,
    merge_compact_dataset,
    parse_nodes,
    norm,
)
from snr_utils import add_awgn_to_target_snr, report_snr_stats, add_awgn_eval

# ---- DBSCAN utilities ----
from dbscan_utils_wisig import (
    tune_dbscan_known_only,
    fit_dbscan_on_known,
    min_dist_to_cores,
)

# ---- HDBSCAN utilities ----
import hdbscan as _hdbscan_lib
from dbscan_utils_wisig import (
    tune_hdbscan_known_only,
    fit_hdbscan_on_known,
    HDBSCANTuneResult,
)

# Repo-relative paths; override via env vars. WEIGHTS_DIR is shared with WiSig_vqvae.py.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEIGHTS_DIR = os.environ.get("RFFI_WEIGHTS_DIR", os.path.join(_REPO_ROOT, "weights"))
DATASET_DIR = os.environ.get("RFFI_WISIG_DATA", os.path.join(_REPO_ROOT, "data", "wifi_dataset"))

# ----------------------- CONFIG ----------------------- #
CONFIG = {
    # dataset
    "dataset_name": "ManyTx",
    "dataset_path": DATASET_DIR,
    "equalized": 1,
    "target_snr_db": None,  # If not None, adds AWGN to lower SNR to this target
    "snr_repeat": 0,        # repeat index -> distinct noise realisation at the same SNR

    # day selection
    "date_mode": "single_day",     # "all" or "single_day"
    "train_day": "2021_03_01",

    # RX selection
    "rx_mode": "single",    # "all" or "single"
    "rx_index": 0,

    # ---------------- OSR TX protocol ----------------
    "tx_trained": 50,
    "enrollment_tx": 10,     # if 0 -> enroll == trained
    "enroll_from_trained": True,  # if True + enrollment_tx>0 -> enroll is a SUBSET of trained TXs
    "tx_rog": 3,

    # ---------------- enrollment split ----------------
    "enroll_init_frac": 0.7,
    "split_seed": 0,

    # ---------------- ONE OSR METHOD + ONE POOL ----------------
    "osr_method": "dbscan",     # "dbscan" | "max" | "entropy"
    "osr_pool": "full",         # "full" | "balanced"   (OSR+NCD share same pool!)

    # ---------------- balancing (only used if osr_pool="balanced") ----------------
    "balance_osr": True,
    "balance_mode": "global",         # "global" or "per_device"
    "balance_seed": 0,
    "balance_per_device_cap": 0,      # 0 -> no cap; else max samples per device before final balancing

    # model
    "num_embeddings": 128,
    "hcf_dim": 30,
    "use_hcf": True,
    "encoder_type": "2d",  # "1d" or "2d"

    # quantizer
    "use_quantizer": True,
    "use_shared_projection": False,  # requires use_quantizer=True
    "commitment_loss_weight": 0.1,
    "codebook_size": 256,

    # 3) enrollment codebook init
    "init_enrol_codebook": True,
    "codebook_init_method": "lbg",  # "kmeans" or "lbg"
    "lbg_split_eps": 1e-2,
    "lbg_max_iter": 50,
    "lbg_tol": 1e-5,
    "kmeans_n_init": 10,
    "enroll_codebook_size": 32,
    "enroll_quantizer_from_pretrained": False,

    # 4) fine-tune (BEFORE augmentation)
    "fine_tune_model": True,
    "batch_size": 32,
    "eval_batch_size": 256,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "epochs": 200,
    "use_early_stopping": True,
    "patience": 15,
    "ft_val_frac_within_init": 0.1,

    # loading / freezing
    "load_pretrained": True,
    "pretrained_path": os.path.join(WEIGHTS_DIR, "wisig_vq_enc2d_ntx0050_acc_0.968.pt"),
    "trained_tx_ids_path": os.path.join(WEIGHTS_DIR, "wisig_vq_enc2d_ntx0050_trained_tx_ids_acc_0.968.npy"),

    "load_encoder": True,
    "load_quantizer": True,
    "load_classifier": False,     # for enrollment_tx>0 you typically don't load; you may still TRAIN on enroll_init
    "freeze_encoder": True,
    "freeze_extra_fc": True,
    "freeze_concat_fc": True,
    "freeze_quantizer": False,
    "freeze_classifier": False,
    "load_strict": True,

    # OSR computation
    "distance_eps": 1e-8,

    # ---------------- DBSCAN OSR tuning ----------------
    "dbscan_mode": "latent",       # "latent" or "entropy"
    "dbscan_standardize": False,   # often True for entropy mode
    "dbscan_val_frac": 0.2,
    "dbscan_min_samples_grid": [10, 12, 15, 20, 25, 30],
    "dbscan_eps_quantiles": np.linspace(0.9, 0.995, 25).tolist(),
    "dbscan_target_reject": 0.03,
    "dbscan_min_coverage": 0.95,
    "dbscan_alpha": 6.0,
    "dbscan_beta": 2.0,
    "dbscan_relax_if_fail": True,

    # ---------------- DBSCAN threshold mode ----------------
    "dbscan_thr_mode": "kfold_calib",  # "eps" | "kfold_calib"

    # K-fold threshold calibration (known-only)
    "calib_reject_rate": 0.05,
    "kfold_calib_K": 10,

    # ---------------- NCD from OSR predicted-rogue ----------------
    "enable_ncd": True,
    "ncd_mode": "latent",
    "ncd_scaler_mode": "fit_on_pred_rogue",  # "none" | "fit_on_pred_rogue" | "reuse_dbscan_scaler"
    "ncd_min_samples": 0,  # 0 -> reuse best min_samples from DBSCAN tuning else 10
    "ncd_eps_strategy": "kdist_quantile",
    "ncd_eps_quantiles": np.linspace(0.9, 0.995, 25).tolist(),

    # ---------------- NCD clustering method ----------------
    "ncd_clustering_method": "hdbscan",   # "dbscan" | "hdbscan"
    "ncd_hdbscan_min_cluster_size_grid": [10, 15, 20, 30, 50],
    "ncd_hdbscan_min_samples_grid": [3, 5, 8, 10, 15],

    # ---------------- codebook augmentation from clusters ----------------
    "augment_codebook_from_clusters": True,
    "augment_use_scaled_points": False,  # False recommended

    # ---------------- rogue split: DISCOVERY vs TEST ----------------
    "rogue_discovery_frac": 0.5,
    "rogue_split_seed": 0,

    # ---------------- codeword-only evaluation ----------------
    "enable_codeword_test": True,



    # ---------------- OSR-weighted HDBSCAN (duplication approximation) ----------------
    "use_osr_weighted_hdbscan": True,          # master switch
    
    # Tiered duplication: percentile thresholds and corresponding copy counts
    "osr_tier_pcts": [20, 50, 80],
    "osr_tier_copies": [1, 3, 5, 10],
    "osr_weight_jitter_std": 1e-5,              # Gaussian noise added to duplicates
    "osr_hdbscan_inflation_factor": 1.0,        # Factor to scale min_cluster_size
    "osr_hdbscan_inflate_min_samples": False,   # Whether to also scale min_samples

    # ---------------- POST-AUG OSR ----------------
    "run_osr_post_aug": True,
    "include_ncd_noise_in_recalibration": False,

    # io
    "save_dir": "osr_outputs_wisig",
    "tag": "osr_vqvae_onepipe_codewordonly",
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)
os.makedirs(CONFIG["save_dir"], exist_ok=True)


# ----------------------- small print helpers ----------------------- #
def print_class_counts(y, name: str):
    y = np.asarray(y).ravel()
    c = Counter(y.tolist())
    total = len(y)
    print(f"\n[{name}] total samples = {total}, num_classes = {len(c)}")
    for k in sorted(c.keys()):
        print(f"  class {k:>3}: {c[k]:>6}  ({100.0*c[k]/total:6.2f}%)")

def print_samples_per_device(name, y_local, tx_names):
    cnt = Counter(np.asarray(y_local).tolist())
    pairs = [(tx_names[i], int(cnt.get(i, 0))) for i in range(len(tx_names))]
    total = int(len(y_local))
    nonzero = [(tx, c) for tx, c in pairs if c > 0]
    print(f"\n[{name}] samples per device (total={total}, devices_with_samples={len(nonzero)}/{len(tx_names)})")
    for tx, c in nonzero:
        print(f"  {tx}: {c}")
    if len(nonzero) == 0:
        print("  (none)")
    vals = [c for _, c in nonzero]
    if vals:
        print(f"[{name}] min={min(vals)}  median={int(np.median(vals))}  max={max(vals)}")


# ----------------------- CONFIG selection utils ----------------------- #
def select_capture_days_for_config(capture_date_list, cfg):
    if cfg["date_mode"] == "single_day":
        day = cfg["train_day"]
        if day is None:
            raise ValueError("CONFIG['train_day'] must be set when date_mode == 'single_day'")
        print(f"Using SINGLE DAY: [{day}]")
        return [day]
    unique_days = sorted(set(capture_date_list))
    print("Using ALL DAYS:", unique_days)
    return unique_days

def select_rx_for_config(rx_list, cfg):
    if cfg["rx_mode"] == "single":
        idx = cfg["rx_index"]
        if not (0 <= idx < len(rx_list)):
            raise ValueError(f"rx_index {idx} out of range for {len(rx_list)} RXs")
        rx_selected = [rx_list[idx]]
        print(f"Using SINGLE RX: {rx_selected[0]}")
        return rx_selected
    rx_selected = list(rx_list)
    print(f"Using ALL RXs: {rx_selected}")
    return rx_selected

def split_indices_70_30(n, init_frac=0.7, seed=0):
    if n <= 1:
        return np.arange(n), np.arange(0)
    rng = np.random.RandomState(seed)
    idx = np.arange(n)
    rng.shuffle(idx)
    n_init = int(np.floor(init_frac * n))
    n_init = max(1, min(n - 1, n_init))
    init_idx = idx[:n_init]
    osr_idx = idx[n_init:]
    return init_idx, osr_idx

def split_train_val_from_init(n_init: int, val_frac=0.1, seed=0):
    if n_init <= 2:
        idx = np.arange(n_init)
        return idx, idx[:0]
    rng = np.random.RandomState(seed + 123)
    idx = np.arange(n_init)
    rng.shuffle(idx)
    n_val = int(np.floor(val_frac * idx.size))
    n_val = max(1, min(idx.size - 1, n_val))
    val_idx = idx[:n_val]
    train_idx = idx[n_val:]
    return train_idx, val_idx


# ----------------------- BALANCING ----------------------- #
def _sample_per_label(y: np.ndarray, k: int, rng: np.random.RandomState, cap_per_label: int = 0) -> np.ndarray:
    labels = np.unique(y)
    idx_out = []
    for lab in labels:
        idx = np.where(y == lab)[0]
        if idx.size == 0:
            continue
        rng.shuffle(idx)
        take = min(idx.size, k)
        if cap_per_label and cap_per_label > 0:
            take = min(take, cap_per_label)
        idx_out.append(idx[:take])
    if len(idx_out) == 0:
        return np.arange(0, dtype=int)
    return np.concatenate(idx_out, axis=0)

def balance_legit_rogue(
    y_legit: np.ndarray,
    y_rogue: np.ndarray,
    mode: str = "global",
    seed: int = 0,
    cap_per_device: int = 0,
):
    rng = np.random.RandomState(seed)
    mode = str(mode).lower().strip()

    idx_leg = np.arange(y_legit.shape[0])
    idx_rog = np.arange(y_rogue.shape[0])

    if mode == "per_device":
        leg_counts = [np.sum(y_legit == lab) for lab in np.unique(y_legit)]
        rog_counts = [np.sum(y_rogue == lab) for lab in np.unique(y_rogue)]
        k_leg = int(np.min(leg_counts)) if len(leg_counts) else 0
        k_rog = int(np.min(rog_counts)) if len(rog_counts) else 0

        if k_leg > 0:
            idx_leg = _sample_per_label(y_legit, k_leg, rng, cap_per_label=cap_per_device)
        if k_rog > 0:
            idx_rog = _sample_per_label(y_rogue, k_rog, rng, cap_per_label=cap_per_device)

    n = min(idx_leg.size, idx_rog.size)
    if n == 0:
        return idx_leg[:0], idx_rog[:0]

    rng.shuffle(idx_leg)
    rng.shuffle(idx_rog)
    return idx_leg[:n], idx_rog[:n]


# ----------------------- NCD helpers ----------------------- #
def kfold_calibrate_threshold_known_only(
    X_known: np.ndarray,
    best_params: dict,
    scaler,                 # can be None
    K: int,
    reject_rate: float,
    seed: int,
):
    """
    K-fold calibration on KNOWN ONLY.
    Score = minDistToCore (distance to nearest DBSCAN core point).
    For each fold:
      - fit DBSCAN on train folds
      - compute scores on val fold
      - thr_fold = quantile(scores_val, 1 - reject_rate)
    Final threshold: median(thr_fold)
    """
    Xk = X_known.astype(np.float32, copy=False)
    if scaler is not None:
        Xk = scaler.transform(Xk)

    K = int(max(2, K))
    r = float(reject_rate)
    r = min(max(r, 1e-6), 0.999999)

    kf = KFold(n_splits=K, shuffle=True, random_state=int(seed))

    thr_folds = []
    for tr_idx, va_idx in kf.split(Xk):
        X_tr = Xk[tr_idx]
        X_va = Xk[va_idx]
        db_fold = fit_dbscan_on_known(X_known=X_tr, best_params=best_params, scaler=None)
        scores_va = min_dist_to_cores(db_fold, X_va).astype(np.float32)
        thr_fold = float(np.quantile(scores_va, 1.0 - r))
        thr_folds.append(thr_fold)

    thr = float(np.median(np.array(thr_folds, dtype=np.float32)))
    return thr, thr_folds

def _cs_breakdown(y_true, yhat, is_outlier, num_classes):
    """
    Exact partition of a closed-set (ENROLL_OSR) evaluation, as counts.

    Buckets are mutually exclusive and sum to n:
      correct     -> predicted its own enrolled device
      other_legit -> predicted a different enrolled device  (0 <= label < num_classes)
      new_class   -> predicted a discovered rogue codeword  (label >= num_classes)
      osr_outlier -> rejected by the post-augmentation OSR check

    Note: the pre-existing `close_set_acc_post_aug` / `err_post_aug_outlier` fields are
    left untouched; this block is additive. Those legacy err_* fractions do not form a
    clean partition (they can sum above 1), which is why counts are reported here.
    """
    y_true = np.asarray(y_true).ravel()
    yhat = np.asarray(yhat).ravel()
    n = int(y_true.shape[0])
    if n == 0:
        return {"n": 0}

    if is_outlier is None:
        is_outlier = np.zeros(n, dtype=bool)
    is_outlier = np.asarray(is_outlier).ravel().astype(bool)

    ok = (~is_outlier) & (yhat == y_true)
    other_legit = (~is_outlier) & (~ok) & (yhat >= 0) & (yhat < num_classes)
    new_class = (~is_outlier) & (~ok) & (yhat >= num_classes)
    # anything left over (e.g. label -1) is bucketed as unassigned so the partition closes
    unassigned = (~is_outlier) & (~ok) & (~other_legit) & (~new_class)

    out = {
        "n": n,
        "n_correct": int(ok.sum()),
        "n_err_other_legit": int(other_legit.sum()),
        "n_err_new_class": int(new_class.sum()),
        "n_err_osr_outlier": int(is_outlier.sum()),
        "n_err_unassigned": int(unassigned.sum()),
    }
    total = (out["n_correct"] + out["n_err_other_legit"] + out["n_err_new_class"]
             + out["n_err_osr_outlier"] + out["n_err_unassigned"])
    out["partition_ok"] = bool(total == n)
    for k in ("correct", "err_other_legit", "err_new_class",
              "err_osr_outlier", "err_unassigned"):
        out[f"frac_{k}"] = out[f"n_{k}"] / float(n)
    print(f"[CW-ENROLL-BREAKDOWN] n={n} correct={out['n_correct']} "
          f"other_legit={out['n_err_other_legit']} new_class={out['n_err_new_class']} "
          f"osr_outlier={out['n_err_osr_outlier']} unassigned={out['n_err_unassigned']}")
    return out


def _rogue_breakdown(y_true_local, yhat, yhat_rog_local, is_outlier, num_classes):
    """
    Exact partition of a rogue evaluation, as counts. Mutually exclusive, sums to n:
      mapped_correct -> mapped to its own rogue identity
      other_rogue    -> mapped to a DIFFERENT rogue's new class
      known_legit    -> predicted an enrolled device       (label < num_classes)
      unmapped       -> landed in a cluster with no rogue mapping
      osr_outlier    -> rejected by the post-augmentation OSR check
    """
    y_true_local = np.asarray(y_true_local).ravel()
    yhat = np.asarray(yhat).ravel()
    yhat_rog_local = np.asarray(yhat_rog_local).ravel()
    n = int(y_true_local.shape[0])
    if n == 0:
        return {"n": 0}

    if is_outlier is None:
        is_outlier = np.zeros(n, dtype=bool)
    is_outlier = np.asarray(is_outlier).ravel().astype(bool)
    live = ~is_outlier

    correct = live & (yhat_rog_local == y_true_local) & (yhat_rog_local != -1)
    known = live & (~correct) & (yhat >= 0) & (yhat < num_classes)
    other_rogue = live & (~correct) & (~known) & (yhat_rog_local != -1)
    unmapped = live & (~correct) & (~known) & (yhat_rog_local == -1)

    out = {
        "n": n,
        "n_mapped_correct": int(correct.sum()),
        "n_err_other_rogue": int(other_rogue.sum()),
        "n_err_known_legit": int(known.sum()),
        "n_err_unmapped": int(unmapped.sum()),
        "n_err_osr_outlier": int(is_outlier.sum()),
    }
    total = sum(v for k, v in out.items() if k.startswith("n_"))
    out["partition_ok"] = bool(total == n)
    for k in ("mapped_correct", "err_other_rogue", "err_known_legit",
              "err_unmapped", "err_osr_outlier"):
        out[f"frac_{k}"] = out[f"n_{k}"] / float(n)
    return out


def _kdist_eps_candidates(X: np.ndarray, k: int, quantiles=(0.90, 0.95, 0.99)) -> np.ndarray:
    from sklearn.neighbors import NearestNeighbors
    if X.shape[0] < max(5, k + 1):
        return np.array([], dtype=np.float64)
    k = max(2, int(k))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(X)
    dists, _ = nn.kneighbors(X)
    kdist = dists[:, -1]
    return np.unique(np.quantile(kdist, quantiles))

def _dbscan_cluster_summary(labels: np.ndarray, true_tx_ids: np.ndarray, sources: np.ndarray):
    out_rows = []
    uniq = sorted([c for c in np.unique(labels) if c != -1])

    for c in uniq:
        idx = np.where(labels == c)[0]
        n = int(idx.size)
        tx_counts = Counter(true_tx_ids[idx].tolist())
        maj_tx, maj_cnt = tx_counts.most_common(1)[0]
        purity = float(maj_cnt / max(1, n))
        top5 = tx_counts.most_common(5)

        src_counts = Counter(sources[idx].tolist())
        n_true_rogue = int(src_counts.get("rogue", 0))
        n_falsepos_enroll = int(src_counts.get("enroll", 0))

        out_rows.append({
            "cluster": int(c),
            "size": n,
            "majority_tx": int(maj_tx),
            "majority_count": int(maj_cnt),
            "purity": purity,
            "top5": [(int(k), int(v)) for k, v in top5],
            "n_true_rogue": n_true_rogue,
            "n_falsepos_enroll": n_falsepos_enroll,
        })
    return out_rows

def run_ncd_dbscan_on_predicted_rogue(
    Z_pred_rogue: np.ndarray,
    true_tx_ids_pred_rogue: np.ndarray,
    sources_pred_rogue: np.ndarray,
    min_samples: int,
    eps_strategy: str,
    eps_candidates_quantiles: list,
    reuse_eps: float = None,
):
    eps_strategy = str(eps_strategy).lower().strip()
    if Z_pred_rogue.shape[0] == 0:
        return {
            "chosen_eps": None,
            "min_samples": int(min_samples),
            "n_pred_rogue": 0,
            "n_clusters": 0,
            "n_noise": 0,
            "labels": [],
            "clusters": [],
            "ari_true_rogue": None,
            "nmi_true_rogue": None,
            "eps_candidates": [],
        }

    eps_candidates = []
    if eps_strategy == "reuse_osr_eps":
        if reuse_eps is None:
            raise ValueError("reuse_eps is None but eps_strategy='reuse_osr_eps'")
        eps_candidates = [float(reuse_eps)]
    elif eps_strategy == "kdist_quantile":
        qs = tuple(float(q) for q in eps_candidates_quantiles)
        cand = _kdist_eps_candidates(Z_pred_rogue, k=min_samples, quantiles=qs)
        eps_candidates = [float(x) for x in cand.tolist()] if cand.size else []
        if len(eps_candidates) == 0:
            eps_candidates = [float(np.median(np.linalg.norm(Z_pred_rogue - Z_pred_rogue.mean(0), axis=1)) + 1e-6)]
    else:
        raise ValueError("ncd_eps_strategy must be 'kdist_quantile' or 'reuse_osr_eps'")

    best = None
    best_score = -1e18

    for eps in eps_candidates:
        db = DBSCAN(eps=float(eps), min_samples=int(min_samples), metric="euclidean")
        lab = db.fit_predict(Z_pred_rogue)

        non_noise = (lab != -1)
        coverage = float(np.mean(non_noise))
        n_clusters = int(len(set(lab)) - (1 if -1 in lab else 0))

        sil = float("nan")
        if np.sum(non_noise) >= 10 and n_clusters >= 2:
            try:
                sil = float(silhouette_score(Z_pred_rogue[non_noise], lab[non_noise]))
            except Exception:
                sil = float("nan")

        sil_eff = sil if not np.isnan(sil) else -1.0
        score = sil_eff + 0.5 * coverage + 0.05 * n_clusters

        if score > best_score:
            best_score = score
            best = (eps, lab, coverage, n_clusters, sil)

    chosen_eps, labels, coverage, n_clusters, sil = best
    n_noise = int(np.sum(labels == -1))
    clusters = _dbscan_cluster_summary(labels, true_tx_ids_pred_rogue, sources_pred_rogue)

    ari = None
    nmi = None
    idx_true_rogue = np.where((sources_pred_rogue == "rogue") & (labels != -1))[0]
    if idx_true_rogue.size >= 10:
        y_true = true_tx_ids_pred_rogue[idx_true_rogue]
        y_pred = labels[idx_true_rogue]
        ari = float(adjusted_rand_score(y_true, y_pred))
        nmi = float(normalized_mutual_info_score(y_true, y_pred))

    return {
        "chosen_eps": float(chosen_eps),
        "min_samples": int(min_samples),
        "n_pred_rogue": int(Z_pred_rogue.shape[0]),
        "coverage_non_noise": float(coverage),
        "silhouette_non_noise": float(sil) if not np.isnan(sil) else None,
        "n_clusters": int(n_clusters),
        "n_noise": int(n_noise),
        "labels": labels.astype(int).tolist(),
        "clusters": clusters,
        "ari_true_rogue": ari,
        "nmi_true_rogue": nmi,
        "eps_candidates": [float(x) for x in eps_candidates],
    }


def run_ncd_hdbscan_on_predicted_rogue(
    Z_pred_rogue: np.ndarray,
    true_tx_ids_pred_rogue: np.ndarray,
    sources_pred_rogue: np.ndarray,
    Z_known: np.ndarray,
    cfg: dict,
):
    """
    NCD clustering using HDBSCAN.
    1) Tune HDBSCAN on 'Z_known' (known/closed-set latents) to find best
       (min_cluster_size, min_samples).
    2) Cluster 'Z_pred_rogue' with those parameters.
    Returns dict with same structure as run_ncd_dbscan_on_predicted_rogue.
    """
    if Z_pred_rogue.shape[0] == 0:
        return {
            "ncd_clustering_method": "hdbscan",
            "min_cluster_size": None,
            "min_samples": None,
            "n_pred_rogue": 0,
            "n_clusters": 0,
            "n_noise": 0,
            "labels": [],
            "clusters": [],
            "ari_true_rogue": None,
            "nmi_true_rogue": None,
            "tuning_n_tried": 0,
        }

    # ---- Tune on known set ----
    hdb_tune = tune_hdbscan_known_only(
        X_known=Z_known,
        standardize=bool(cfg.get("dbscan_standardize", False)),
        val_frac=float(cfg.get("dbscan_val_frac", 0.2)),
        seed=int(cfg.get("split_seed", 0)),
        min_cluster_size_grid=tuple(int(x) for x in cfg.get("ncd_hdbscan_min_cluster_size_grid", [10, 15, 20, 30, 50])),
        min_samples_grid=tuple(int(x) for x in cfg.get("ncd_hdbscan_min_samples_grid", [3, 5, 8, 10, 15])),
        target_reject=float(cfg.get("dbscan_target_reject", 0.03)),
        min_coverage=float(cfg.get("dbscan_min_coverage", 0.60)),
        alpha=float(cfg.get("dbscan_alpha", 2.0)),
        beta=float(cfg.get("dbscan_beta", 0.5)),
        relax_if_fail=bool(cfg.get("dbscan_relax_if_fail", True)),
    )
    bp = hdb_tune.best_params
    print(f"[NCD-HDBSCAN] Tuned on known set -> min_cluster_size={bp['min_cluster_size']}, min_samples={bp['min_samples']}  ({len(hdb_tune.tried)} configs tried)")

    # ---- Adjust parameters for OSR weighting ----
    mcs = int(bp["min_cluster_size"])
    ms = int(bp["min_samples"])
    if cfg.get("use_osr_weighted_hdbscan", False):
        inflation = float(cfg.get("osr_hdbscan_inflation_factor", 1.0))
        if inflation > 1.0:
            mcs = max(mcs, int(mcs * inflation))
            if bool(cfg.get("osr_hdbscan_inflate_min_samples", False)):
                ms = max(ms, int(ms * inflation))
            print(f"[NCD-HDBSCAN] Inflated by factor {inflation} -> min_cluster_size={mcs}, min_samples={ms}")

    # ---- Cluster predicted-rogue ----
    clusterer = _hdbscan_lib.HDBSCAN(
        min_cluster_size=mcs,
        min_samples=ms,
        metric="euclidean",
    )
    labels = clusterer.fit_predict(Z_pred_rogue)

    non_noise = (labels != -1)
    coverage = float(np.mean(non_noise))
    n_clusters = int(len(set(labels)) - (1 if -1 in labels else 0))
    n_noise = int(np.sum(labels == -1))

    sil = float("nan")
    if np.sum(non_noise) >= 10 and n_clusters >= 2:
        try:
            sil = float(silhouette_score(Z_pred_rogue[non_noise], labels[non_noise]))
        except Exception:
            sil = float("nan")

    clusters = _dbscan_cluster_summary(labels, true_tx_ids_pred_rogue, sources_pred_rogue)

    ari = None
    nmi = None
    idx_true_rogue = np.where((sources_pred_rogue == "rogue") & (labels != -1))[0]
    if idx_true_rogue.size >= 10:
        y_true = true_tx_ids_pred_rogue[idx_true_rogue]
        y_pred = labels[idx_true_rogue]
        ari = float(adjusted_rand_score(y_true, y_pred))
        nmi = float(normalized_mutual_info_score(y_true, y_pred))

    return {
        "ncd_clustering_method": "hdbscan",
        "min_cluster_size": int(bp["min_cluster_size"]),
        "min_samples": int(bp["min_samples"]),
        "n_pred_rogue": int(Z_pred_rogue.shape[0]),
        "coverage_non_noise": float(coverage),
        "silhouette_non_noise": float(sil) if not np.isnan(sil) else None,
        "n_clusters": int(n_clusters),
        "n_noise": int(n_noise),
        "labels": labels.astype(int).tolist(),
        "clusters": clusters,
        "ari_true_rogue": ari,
        "nmi_true_rogue": nmi,
        "tuning_n_tried": int(len(hdb_tune.tried)),
        "tuning_best_params": bp,
    }


# ----------------------- OSR-weighted HDBSCAN via duplication ----------------------- #
def osr_weighted_replicate(
    X_open: np.ndarray,
    osr_scores: np.ndarray,
    cfg: dict,
):
    """
    Duplicate each open-set point proportionally to its OSR-derived weight.

    Returns:
        X_rep       : replicated feature matrix  [sum(r_i), D]
        orig_idx    : mapping replicated -> original index  [sum(r_i)]
        rep_counts  : replication count per original point  [N]
        weights     : normalized weight per original point  [N]
    """
    N = X_open.shape[0]
    s = osr_scores.copy().astype(np.float64)

    # ---- 2) Assign Replications based on Tiered Scheme ----
    # Higher scores = more confidently unknown/rogue
    tier_pcts = cfg.get("osr_tier_pcts", [80, 90, 95])
    tier_copies = cfg.get("osr_tier_copies", [1, 3, 5, 8])
    
    rep_counts = np.ones(N, dtype=int) * tier_copies[0]
    for i, pct in enumerate(tier_pcts):
        cutoff = float(np.percentile(s, pct))
        rep_counts[s >= cutoff] = tier_copies[i + 1]
        
    r_max = max(tier_copies)
    weights = rep_counts.astype(np.float64) / max(1.0, float(r_max))

    # ---- 3) build replicated dataset ----
    X_rep = np.repeat(X_open, rep_counts, axis=0)
    
    # Apply jitter to duplicates to prevent core distance from collapsing to 0.0
    jitter_std = float(cfg.get("osr_weight_jitter_std", 1e-5))
    if jitter_std > 0.0:
        noise = np.random.normal(0.0, jitter_std, size=X_rep.shape).astype(np.float32)
        X_rep = X_rep + noise
        
    orig_idx = np.repeat(np.arange(N), rep_counts)

    # ---- diagnostics ----
    print(f"[OSR-WEIGHT] scheme=tiered")
    print(f"[OSR-WEIGHT] tiers: pcts={tier_pcts} -> copies={tier_copies}")
    print(f"[OSR-WEIGHT] weight stats: min={weights.min():.4f}  mean={weights.mean():.4f}  max={weights.max():.4f}")
    print(f"[OSR-WEIGHT] replication counts: min={rep_counts.min()}  mean={rep_counts.mean():.2f}  max={rep_counts.max()}")
    hist_counts = np.bincount(rep_counts, minlength=r_max + 1)
    for r_val in range(1, r_max + 1):
        if hist_counts[r_val] > 0:
            print(f"[OSR-WEIGHT]   r={r_val}: {hist_counts[r_val]} points ({100.0 * hist_counts[r_val] / N:.1f}%)")
    print(f"[OSR-WEIGHT] original={N}  replicated={X_rep.shape[0]}  avg_factor={X_rep.shape[0] / max(1, N):.2f}")

    return X_rep, orig_idx, rep_counts, weights.astype(np.float32)


def _majority_vote_project_labels(
    labels_rep: np.ndarray,
    orig_idx: np.ndarray,
    n_original: int,
):
    """
    Project replicated HDBSCAN labels back to original points via majority vote.

    Returns:
        labels_orig : [n_original] cluster label per original point (-1 = noise)
    """
    labels_orig = np.full(n_original, -1, dtype=int)
    for i in range(n_original):
        lab_i = labels_rep[orig_idx == i]
        non_noise = lab_i[lab_i != -1]
        if len(non_noise) == 0:
            labels_orig[i] = -1
        else:
            counts = Counter(non_noise.tolist())
            labels_orig[i] = counts.most_common(1)[0][0]
    return labels_orig


# ----------------------- OSR metrics helpers ----------------------- #
def roc_auc_and_best_threshold(y_true: np.ndarray, scores: np.ndarray):
    def _compute(s):
        fpr, tpr, thr = roc_curve(y_true, s, pos_label=1)
        auc_val = auc(fpr, tpr)
        j = tpr - fpr
        finite = np.isfinite(thr)
        if np.any(finite):
            j2 = j.copy()
            j2[~finite] = -np.inf
            idx = int(np.argmax(j2))
        else:
            idx = int(np.argmax(j))
        best_thr = float(thr[idx])
        return float(auc_val), best_thr, (fpr, tpr, thr)

    auc1, thr1, roc1 = _compute(scores)
    auc2, thr2, roc2 = _compute(-scores)

    if auc1 >= auc2:
        return auc1, "scores", thr1, roc1, auc2
    else:
        return auc2, "-scores", thr2, roc2, auc1

def osr_confusion_and_acc(y_true_unknown: np.ndarray, y_pred_unknown: np.ndarray):
    y_true_unknown = y_true_unknown.astype(np.int32).ravel()
    y_pred_unknown = y_pred_unknown.astype(np.int32).ravel()

    TP = int(np.sum((y_true_unknown == 1) & (y_pred_unknown == 1)))
    TN = int(np.sum((y_true_unknown == 0) & (y_pred_unknown == 0)))
    FP = int(np.sum((y_true_unknown == 0) & (y_pred_unknown == 1)))
    FN = int(np.sum((y_true_unknown == 1) & (y_pred_unknown == 0)))

    acc = float(np.mean(y_true_unknown == y_pred_unknown)) if y_true_unknown.size else float("nan")
    return {"TP": TP, "TN": TN, "FP": FP, "FN": FN, "acc": acc}

def save_roc_plot(fpr, tpr, auc_val, path, title):
    plt.figure()
    plt.plot(fpr, tpr)
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{title} (AUC={auc_val:.4f})")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


# ----------------------- HCF from IQ (3 features) ----------------------- #
def compute_hcf_3_from_iq(sig_256x2: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    I = sig_256x2[:, 0].astype(np.float64)
    Q = sig_256x2[:, 1].astype(np.float64)

    pI = np.var(I)
    pQ = np.var(Q)
    iq_imb = (pI - pQ) / (pI + pQ + eps)

    x = I + 1j * Q
    dphi = np.angle(x[1:] * np.conj(x[:-1]) + 0j)
    cfo_proxy = np.mean(dphi)

    lo_proxy = np.abs(np.mean(x))
    return np.array([iq_imb, cfo_proxy, lo_proxy], dtype=np.float32)


# ----------------------- Dataset Wrapper ----------------------- #
class WiSigIQHCFDataset(Dataset):
    def __init__(self, signals: np.ndarray, labels: np.ndarray, use_hcf: bool, encoder_type: str):
        self.use_hcf = use_hcf
        self.encoder_type = encoder_type.lower()
        if self.encoder_type not in ("1d", "2d"):
            raise ValueError("encoder_type must be '1d' or '2d'")

        self.signals = signals.astype(np.float32)
        self.labels = labels.astype(np.int64)

        if self.use_hcf:
            feats = [compute_hcf_3_from_iq(s) for s in self.signals]
            self.hcf = np.stack(feats, axis=0).astype(np.float32)
        else:
            self.hcf = None

    def __len__(self):
        return self.signals.shape[0]

    def __getitem__(self, idx):
        s = self.signals[idx]
        if self.encoder_type == "1d":
            x = torch.from_numpy(s).float().permute(1, 0).contiguous()
        else:
            x = torch.from_numpy(s).float().unsqueeze(0)

        y = torch.tensor(self.labels[idx], dtype=torch.long)

        if self.use_hcf:
            h = torch.from_numpy(self.hcf[idx]).float()
            return x, h, y
        return x, y


# ----------------------- Encoder Blocks (1D) ----------------------- #
class ResBlock1D(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=5, stride=1, first_layer=False):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, stride=1, padding=pad)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.relu = nn.ReLU(inplace=True)

        self.downsample = None
        if first_layer or (in_ch != out_ch) or (stride != 1):
            self.downsample = nn.Sequential(
                nn.Conv1d(in_ch, out_ch, kernel_size=1, stride=stride),
                nn.BatchNorm1d(out_ch)
            )

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)

class IQFeatureExtractor1D(nn.Module):
    def __init__(self, num_embeddings: int, dropout_p: float = 0.35):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(2, 32, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(32),
            nn.ReLU(inplace=True),
        )
        self.rb1 = ResBlock1D(32, 32)
        self.rb2 = ResBlock1D(32, 32)
        self.rb3 = ResBlock1D(32, 64, stride=2, first_layer=True)
        self.rb4 = ResBlock1D(64, 64)
        self.rb5 = ResBlock1D(64, 128, stride=2, first_layer=True)
        self.rb6 = ResBlock1D(128, 128)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc = nn.Linear(128, num_embeddings)

    def forward(self, x):
        x = self.stem(x)
        x = self.rb1(x); x = self.rb2(x)
        x = self.rb3(x); x = self.rb4(x)
        x = self.rb5(x); x = self.rb6(x)
        x = self.pool(x).squeeze(-1)
        x = self.fc(x)
        x = self.dropout(x)
        return F.normalize(x, p=2, dim=1)


# ----------------------- Encoder Blocks (2D) ----------------------- #
class ResBlock2D(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, first_layer: bool = False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size, stride=1, padding=kernel_size // 2)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = None
        if first_layer or in_channels != out_channels or stride != 1:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)

class IQFeatureExtractor2D(nn.Module):
    def __init__(self, num_embeddings: int, dropout_p: float = 0.35):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, kernel_size=7, stride=2, padding=3)
        self.rb1 = ResBlock2D(32, 32)
        self.rb2 = ResBlock2D(32, 32)
        self.rb3 = ResBlock2D(32, 64, first_layer=True)
        self.rb4 = ResBlock2D(64, 64)
        self.rb5 = ResBlock2D(64, 128, first_layer=True)
        self.rb6 = ResBlock2D(128, 128)
        self.avg_pool = nn.AvgPool2d(kernel_size=(2, 1), stride=(2, 1))
        self.dropout = nn.Dropout(p=dropout_p)

        with torch.no_grad():
            dummy = torch.zeros(1, 1, 256, 2)
            d = self._forward_conv(dummy)
            flat_dim = d.view(1, -1).shape[1]
        self.fc = nn.Linear(flat_dim, num_embeddings)

    def _forward_conv(self, x):
        x = F.relu(self.conv1(x))
        x = self.rb1(x); x = self.rb2(x)
        x = self.rb3(x); x = self.rb4(x)
        x = self.rb5(x); x = self.rb6(x)
        x = self.avg_pool(x)
        return x

    def forward(self, x):
        x = self._forward_conv(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        x = self.dropout(x)
        return F.normalize(x, p=2, dim=1)


# ----------------------- Quantizer ----------------------- #
class FixedRateVectorQuantizer(nn.Module):
    def __init__(self, num_embeddings: int, codebook_size: int, commitment_loss_weight=0.1):
        super().__init__()
        self.d = num_embeddings
        self.p = codebook_size
        self.commitment_loss_weight = commitment_loss_weight
        self.codebook = nn.Embedding(self.p, self.d)
        self.codebook.weight.data.uniform_(-1 / self.p, 1 / self.p)

    def forward(self, input_data, projection=None):
        cb = self.codebook.weight
        if projection is not None:
            cb = projection(cb)

        distances = (torch.sum(input_data ** 2, dim=1, keepdim=True)
                     + torch.sum(cb ** 2, dim=1)
                     - 2 * torch.matmul(input_data, cb.t()))
        encoding_indices = torch.argmin(distances, dim=1)
        encodings = F.one_hot(encoding_indices, num_classes=self.p).float()
        quantized = torch.matmul(encodings, cb)

        codebook_loss = F.mse_loss(quantized.detach(), input_data)
        commitment_loss = self.commitment_loss_weight * F.mse_loss(quantized, input_data.detach())

        quantized = input_data + (quantized - input_data).detach()
        return quantized, commitment_loss, codebook_loss, encoding_indices


# ----------------------- Model ----------------------- #
class VQVAE_IQ_HCF(nn.Module):
    def __init__(
        self,
        num_embeddings: int,
        hcf_dim: int,
        codebook_size: int,
        num_classes: int,
        use_quantizer: bool,
        encoder_type: str = "1d",
        commitment_loss_weight: float = 0.1,
        use_shared_projection: bool = False,
    ):
        super().__init__()
        self.use_quantizer = use_quantizer
        self.use_shared_projection = use_shared_projection
        if use_shared_projection and not use_quantizer:
            raise ValueError("use_shared_projection requires use_quantizer=True")
        self.encoder_type = encoder_type.lower()
        if self.encoder_type not in ("1d", "2d"):
            raise ValueError("encoder_type must be '1d' or '2d'")

        if self.encoder_type == "1d":
            self.encoder = IQFeatureExtractor1D(num_embeddings=num_embeddings)
        else:
            self.encoder = IQFeatureExtractor2D(num_embeddings=num_embeddings)

        self.extra_fc = nn.Sequential(nn.Linear(3, hcf_dim), nn.ReLU())
        self.concat_fc = nn.Sequential(nn.Linear(num_embeddings + hcf_dim, num_embeddings), nn.ReLU())

        self.classifier = nn.Sequential(
            nn.Linear(num_embeddings, num_embeddings // 2),
            nn.ReLU(),
            nn.Linear(num_embeddings // 2, num_embeddings // 4),
            nn.ReLU(),
            nn.Linear(num_embeddings // 4, num_classes),
        )

        self.quantizer = None
        if self.use_quantizer:
            self.quantizer = FixedRateVectorQuantizer(
                num_embeddings=num_embeddings,
                codebook_size=codebook_size,
                commitment_loss_weight=commitment_loss_weight,
            )

        # Shared projection: linear layer (no activation) applied to encoder
        # output and to quantizer codebook entries with the same weights
        self.shared_projection = None
        if self.use_shared_projection:
            self.shared_projection = nn.Linear(num_embeddings, num_embeddings, bias=False)

    def forward(self, x_iq, extra_features, return_latents=False):
        z_e = self.encoder(x_iq)
        if self.shared_projection is not None:
            z_e = self.shared_projection(z_e)
        h = self.extra_fc(extra_features)
        combined = torch.cat([z_e, h], dim=1)
        combined = self.concat_fc(combined)
        combined = F.normalize(combined, p=2, dim=1)

        if self.use_quantizer:
            z_q, commit_loss, codebook_loss, code_idx = self.quantizer(combined, projection=self.shared_projection)
            qloss = commit_loss + codebook_loss
            logits = self.classifier(z_q)
            if return_latents:
                return logits, qloss, code_idx, combined
            return logits, qloss, code_idx

        logits = self.classifier(combined)
        if return_latents:
            return logits, None, None, combined
        return logits, None, None


# ----------------------- Loading / freezing ----------------------- #
def _strip_wrappers(sd: dict) -> dict:
    if isinstance(sd, dict) and "state_dict" in sd and isinstance(sd["state_dict"], dict):
        sd = sd["state_dict"]
    if isinstance(sd, dict) and len(sd) > 0:
        if all(k.startswith("module.") for k in sd.keys()):
            sd = {k[len("module."):]: v for k, v in sd.items()}
        if all(k.startswith("model.") for k in sd.keys()):
            sd = {k[len("model."):]: v for k, v in sd.items()}
    return sd

def load_components_separately(model: VQVAE_IQ_HCF, ckpt_path: str, cfg: dict, device: torch.device):
    if not os.path.isfile(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    raw = torch.load(ckpt_path, map_location=device)
    strict = bool(cfg.get("load_strict", False))

    # --------- (B) component checkpoint ---------
    if isinstance(raw, dict) and ("encoder" in raw) and isinstance(raw["encoder"], dict):
        enc_sd = {}
        for k, v in raw["encoder"].items():
            kk = re.sub(r"^resblock(\d+)\.", lambda m: f"rb{m.group(1)}.", k)
            enc_sd[kk] = v

        if cfg.get("load_encoder", True):
            miss, unexp = model.encoder.load_state_dict(enc_sd, strict=strict)
            print(f"[LOAD] encoder (component) strict={strict} missing={len(miss)} unexpected={len(unexp)}")

            miss, unexp = model.extra_fc.load_state_dict(raw["extra_fc"], strict=strict)
            print(f"[LOAD] extra_fc (component) strict={strict} missing={len(miss)} unexpected={len(unexp)}")

            miss, unexp = model.concat_fc.load_state_dict(raw["concat_fc"], strict=strict)
            print(f"[LOAD] concat_fc (component) strict={strict} missing={len(miss)} unexpected={len(unexp)}")

        if cfg.get("load_classifier", True):
            miss, unexp = model.classifier.load_state_dict(raw["classifier"], strict=strict)
            print(f"[LOAD] classifier (component) strict={strict} missing={len(miss)} unexpected={len(unexp)}")

        if cfg.get("load_quantizer", True):
            if model.quantizer is None:
                print("[LOAD] quantizer requested but model.use_quantizer=False -> skipping.")
            else:
                qsd = raw.get("quantizer", None)
                if qsd is None:
                    raise RuntimeError("Checkpoint quantizer is None but current run expects quantizer.")
                miss, unexp = model.quantizer.load_state_dict(qsd, strict=strict)
                print(f"[LOAD] quantizer (component) strict={strict} missing={len(miss)} unexpected={len(unexp)}")

        # Load shared_projection if available
        if model.shared_projection is not None:
            sp_sd = raw.get("shared_projection", None)
            if sp_sd is not None:
                miss, unexp = model.shared_projection.load_state_dict(sp_sd, strict=strict)
                print(f"[LOAD] shared_projection (component) strict={strict} missing={len(miss)} unexpected={len(unexp)}")
            else:
                print("[LOAD] shared_projection: not in checkpoint (keeping random init)")

        print("[PRETRAIN] loaded from component checkpoint format.")
        return

    # --------- (A) flat state_dict checkpoint ---------
    sd = _strip_wrappers(raw)
    if not isinstance(sd, dict):
        raise RuntimeError(f"Bad checkpoint format. type={type(sd)}")

    enc_sd = {}
    for k, v in sd.items():
        if "backbone.encoder." in k:
            kk = k.split("backbone.encoder.", 1)[1]
            kk = re.sub(r"^resblock(\d+)\.", lambda m: f"rb{m.group(1)}.", kk)
            enc_sd[kk] = v
    if len(enc_sd) == 0:
        for k, v in sd.items():
            if k.startswith("encoder."):
                kk = k[len("encoder."):]
                kk = re.sub(r"^resblock(\d+)\.", lambda m: f"rb{m.group(1)}.", kk)
                enc_sd[kk] = v
    if len(enc_sd) == 0:
        raise RuntimeError("enc_sd is empty. Your checkpoint key prefix is different.")

    def extract_after_token(sd_: dict, token: str) -> dict:
        out = {}
        for k_, v_ in sd_.items():
            if token in k_:
                out[k_.split(token, 1)[1]] = v_
        return out

    extra_sd  = extract_after_token(sd, "extra_fc.")
    concat_sd = extract_after_token(sd, "concat_fc.")
    qnt_sd    = extract_after_token(sd, "quantizer.")
    cls_sd    = extract_after_token(sd, "classifier.")
    if len(cls_sd) == 0:
        cls_sd = extract_after_token(sd, "fc.")

    if cfg.get("load_encoder", True):
        miss, unexp = model.encoder.load_state_dict(enc_sd, strict=strict)
        print(f"[LOAD] encoder strict={strict} missing={len(miss)} unexpected={len(unexp)}")
        miss, unexp = model.extra_fc.load_state_dict(extra_sd, strict=strict)
        print(f"[LOAD] extra_fc strict={strict} missing={len(miss)} unexpected={len(unexp)}")
        miss, unexp = model.concat_fc.load_state_dict(concat_sd, strict=strict)
        print(f"[LOAD] concat_fc strict={strict} missing={len(miss)} unexpected={len(unexp)}")

    if cfg.get("load_classifier", True):
        if len(cls_sd) == 0:
            print("[LOAD] classifier: no classifier.* keys in checkpoint (skipping).")
        else:
            miss, unexp = model.classifier.load_state_dict(cls_sd, strict=strict)
            print(f"[LOAD] classifier strict={strict} missing={len(miss)} unexpected={len(unexp)}")

    if cfg.get("load_quantizer", True):
        if model.quantizer is None:
            print("[LOAD] quantizer requested but model.use_quantizer=False -> skipping.")
        else:
            if len(qnt_sd) == 0:
                print("[LOAD] quantizer: no quantizer keys in checkpoint (skipping).")
            else:
                miss, unexp = model.quantizer.load_state_dict(qnt_sd, strict=strict)
                print(f"[LOAD] quantizer strict={strict} missing={len(miss)} unexpected={len(unexp)}")

    # shared_projection
    if model.shared_projection is not None:
        proj_sd = extract_after_token(sd, "shared_projection.")
        if len(proj_sd) > 0:
            miss, unexp = model.shared_projection.load_state_dict(proj_sd, strict=strict)
            print(f"[LOAD] shared_projection strict={strict} missing={len(miss)} unexpected={len(unexp)}")
        else:
            print("[LOAD] shared_projection: no keys in checkpoint (keeping random init)")

def freeze_components(model: VQVAE_IQ_HCF, cfg: dict):
    def _freeze(module: nn.Module, do_freeze: bool, name: str):
        if module is None:
            return
        for p in module.parameters():
            p.requires_grad = (not do_freeze)
        print(f"[FREEZE] {name}: {'frozen' if do_freeze else 'trainable'}")

    _freeze(model.encoder,   bool(cfg.get("freeze_encoder", False)),   "encoder")
    _freeze(model.extra_fc,  bool(cfg.get("freeze_extra_fc", False)),  "extra_fc")
    _freeze(model.concat_fc, bool(cfg.get("freeze_concat_fc", False)), "concat_fc")
    _freeze(model.classifier,bool(cfg.get("freeze_classifier", False)),"classifier")
    _freeze(model.quantizer, bool(cfg.get("freeze_quantizer", False)), "quantizer")
    _freeze(model.shared_projection, bool(cfg.get("freeze_encoder", False)), "shared_projection (tied to encoder)")

def count_trainable_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ----------------------- Training helpers ----------------------- #
def compute_class_weights_from_labels(y: np.ndarray, n_classes: int):
    counts = np.bincount(y.astype(np.int64), minlength=n_classes).astype(np.float64)
    counts = np.maximum(counts, 1.0)
    mx = float(np.max(counts))
    w = (mx / counts).astype(np.float32)
    return w

def train_model_supervised(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    cls_weights: np.ndarray,
    epochs: int,
    patience: int,
    lr: float,
    weight_decay: float,
    save_path: str,
    use_early_stopping: bool = True,
):
    class_weights_tensor = torch.tensor(cls_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=weight_decay)

    best_val = float("inf")
    best_state = None
    bad = 0

    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        tr_n = 0

        for x, h, y in train_loader:
            x = x.to(device); h = h.to(device); y = y.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits, qloss, _ = model(x, h, return_latents=False)
            loss = criterion(logits, y)
            if qloss is not None:
                loss = loss + qloss
            loss.backward()
            optimizer.step()
            tr_loss += float(loss.item()) * x.size(0)
            tr_n += x.size(0)

        model.eval()
        va_loss = 0.0
        va_n = 0
        with torch.no_grad():
            for x, h, y in val_loader:
                x = x.to(device); h = h.to(device); y = y.to(device)
                logits, qloss, _ = model(x, h, return_latents=False)
                loss = criterion(logits, y)
                if qloss is not None:
                    loss = loss + qloss
                va_loss += float(loss.item()) * x.size(0)
                va_n += x.size(0)

        tr_loss /= max(1, tr_n)
        va_loss /= max(1, va_n)
        print(f"[FT-SUP] Epoch {epoch:03d}/{epochs} train_loss={tr_loss:.4f} val_loss={va_loss:.4f}")

        if va_loss < best_val - 1e-6:
            best_val = va_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(model.state_dict(), save_path)
            print(f"  -> saved best to {save_path}")
            bad = 0
        else:
            bad += 1

        if use_early_stopping and bad >= patience:
            print(f"  -> early stopping (no improvement for {patience} epochs)")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model


# ----------------------- LBG ----------------------- #
def _assign_clusters(X: np.ndarray, C: np.ndarray):
    d2 = (
        np.sum(X * X, axis=1, keepdims=True)
        + np.sum(C * C, axis=1)[None, :]
        - 2.0 * X @ C.T
    )
    lab = np.argmin(d2, axis=1)
    dmin = d2[np.arange(X.shape[0]), lab]
    return lab, dmin

def lbg_codebook(X: np.ndarray, K: int, split_eps: float = 1e-2, max_iter: int = 50, tol: float = 1e-5):
    if X.ndim != 2:
        raise ValueError("X must be 2D (N,D)")
    N, D = X.shape
    if N < K:
        raise ValueError(f"Need N>=K. Got N={N}, K={K}")

    C = np.mean(X, axis=0, keepdims=True)

    while C.shape[0] < K:
        C = np.vstack([C * (1.0 + split_eps), C * (1.0 - split_eps)])
        if C.shape[0] > K:
            C = C[:K]

        prev_dist = np.inf
        for _ in range(max_iter):
            lab, dmin = _assign_clusters(X, C)
            dist = float(np.mean(dmin))

            for k in range(C.shape[0]):
                idx = np.where(lab == k)[0]
                if idx.size > 0:
                    C[k] = np.mean(X[idx], axis=0)
                else:
                    C[k] = X[np.random.randint(0, N)]

            if abs(prev_dist - dist) / (prev_dist + 1e-12) < tol:
                break
            prev_dist = dist
    return C

def _closest_power_of_two(x: float) -> int:
    if x <= 1.0:
        return 1
    return int(2 ** int(np.round(np.log2(x))))

def _floor_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return int(2 ** int(np.floor(np.log2(n))))


# ----------------------- OSR computations ----------------------- #
@torch.no_grad()
def extract_prequant_latents(model: VQVAE_IQ_HCF, loader: DataLoader, use_hcf: bool):
    model.eval()
    latents = []
    for batch in loader:
        if use_hcf:
            x, h, _ = batch
            x = x.to(device); h = h.to(device)
            _, _, _, combined = model(x, h, return_latents=True)
            latents.append(combined.detach().cpu().float().numpy())
        else:
            x, _ = batch
            x = x.to(device)
            h = torch.zeros((x.shape[0], 3), device=device, dtype=torch.float32)
            _, _, _, combined = model(x, h, return_latents=True)
            latents.append(combined.detach().cpu().float().numpy())

    if len(latents) == 0:
        d = model.quantizer.d if model.quantizer is not None else CONFIG["num_embeddings"]
        return np.zeros((0, d), dtype=np.float32)
    return np.concatenate(latents, axis=0)

def compute_invdist_vectors(latents: np.ndarray, codebook: np.ndarray, eps: float = 1e-8):
    if latents.shape[0] == 0:
        return np.zeros((0, codebook.shape[0]), dtype=np.float32)
    x2 = np.sum(latents * latents, axis=1, keepdims=True)
    c2 = np.sum(codebook * codebook, axis=1, keepdims=True).T
    d2 = np.maximum(x2 + c2 - 2.0 * (latents @ codebook.T), 0.0)
    dist = np.sqrt(d2 + 1e-12)
    invdist = 1.0 / (dist + eps)
    return invdist.astype(np.float32)

def osr_scores_from_invdist(invdist: np.ndarray, eps: float = 1e-12):
    if invdist.shape[0] == 0:
        return np.zeros((0,), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    score_max = np.max(invdist, axis=1).astype(np.float32)
    denom = np.sum(invdist, axis=1, keepdims=True) + eps
    p = invdist / denom
    entropy = -(p * np.log(p + eps)).sum(axis=1).astype(np.float32)
    return score_max, entropy


# ----------------------- CODEWORD-ONLY classification ----------------------- #
def predict_by_codewords(Z: np.ndarray, codebook: np.ndarray, codeword_labels: np.ndarray):
    """
    Z: (N,D)
    codebook: (P,D)
    codeword_labels: (P,)
    Returns:
      yhat: (N,)
      nn_idx: (N,)
      nn_dist: (N,)
    """
    if Z.shape[0] == 0:
        return np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.int64), np.zeros((0,), dtype=np.float32)

    Z = Z.astype(np.float32, copy=False)
    C = codebook.astype(np.float32, copy=False)

    x2 = np.sum(Z * Z, axis=1, keepdims=True)
    c2 = np.sum(C * C, axis=1, keepdims=True).T
    d2 = np.maximum(x2 + c2 - 2.0 * (Z @ C.T), 0.0)
    nn_idx = np.argmin(d2, axis=1).astype(np.int64)
    yhat = codeword_labels[nn_idx].astype(np.int64)
    nn_dist = np.sqrt(d2[np.arange(Z.shape[0]), nn_idx] + 1e-12).astype(np.float32)
    return yhat, nn_idx, nn_dist

def _check_outliers_post_aug(Z, codebook, cfg, tune_res, db, thr):
    """
    Check if test points are outliers according to the post-augmentation re-tuned OSR dbscan.
    Points outside the new threshold are classified as True (Outliers).
    """
    if tune_res is None or db is None:
        return np.zeros(Z.shape[0], dtype=bool)

    mode = str(cfg.get("dbscan_mode", "latent")).lower().strip()
    if mode == "latent":
        X = Z
    else:
        inv = compute_invdist_vectors(Z, codebook, eps=float(cfg["distance_eps"]))
        _, ent = osr_scores_from_invdist(inv)
        X = ent.reshape(-1, 1)

    X_s = tune_res.scaler.transform(X) if tune_res.scaler is not None else X
    scores = min_dist_to_cores(db, X_s).astype(np.float32)
    return scores > float(thr)


@torch.no_grad()
def label_original_codewords_with_classifier(model: VQVAE_IQ_HCF) -> np.ndarray:
    """
    Label original codewords by classifier predictions.
    Only used ONCE after (optional) fine-tune, before augmentation.
    """
    if model.quantizer is None:
        raise RuntimeError("No quantizer in model.")
    C = model.quantizer.codebook.weight.detach().to(device)  # (P,D)
    model.classifier.eval()
    logits = model.classifier(C)  # (P,num_classes)
    lab = torch.argmax(logits, dim=1).detach().cpu().numpy().astype(np.int64)
    return lab


# ----------------------- Codebook augmentation WITH label append ----------------------- #
def append_codewords_and_labels(
    model: VQVAE_IQ_HCF,
    codeword_labels: np.ndarray,
    new_C: np.ndarray,
    new_L: np.ndarray,
    device: torch.device
):
    """
    Appends codewords to model.quantizer.codebook and appends corresponding labels.
    Returns: (new_codebook_np, new_codeword_labels_np)
    """
    if model.quantizer is None:
        raise RuntimeError("Model has no quantizer.")

    new_C = np.asarray(new_C, dtype=np.float32)
    new_L = np.asarray(new_L, dtype=np.int64).ravel()
    if new_C.ndim != 2:
        raise ValueError("new_C must be 2D (Kadd, D)")
    Kadd, D = new_C.shape

    old_w = model.quantizer.codebook.weight.detach().cpu().float().numpy()
    old_p, old_d = old_w.shape
    if D != old_d:
        raise ValueError(f"Dim mismatch: new_C has D={D}, codebook has D={old_d}")
    if new_L.shape[0] != Kadd:
        raise ValueError(f"Label mismatch: new_L has {new_L.shape[0]} but new_C has {Kadd}")

    merged = np.concatenate([old_w, new_C], axis=0).astype(np.float32)
    merged = merged / (np.linalg.norm(merged, axis=1, keepdims=True) + 1e-12)

    merged_labels = np.concatenate([codeword_labels.astype(np.int64), new_L], axis=0).astype(np.int64)

    new_p = int(merged.shape[0])
    new_q = FixedRateVectorQuantizer(
        num_embeddings=old_d,
        codebook_size=new_p,
        commitment_loss_weight=float(model.quantizer.commitment_loss_weight),
    ).to(device)

    with torch.no_grad():
        new_q.codebook.weight.copy_(torch.from_numpy(merged).to(device))

    model.quantizer = new_q
    print(f"[CB-AUG] Expanded codebook: old_p={old_p} + {Kadd} -> new_p={new_p}")
    return merged, merged_labels


# ----------------------- TX selection helpers from your version ----------------------- #
def load_trained_tx_ids(cfg: dict) -> np.ndarray:
    p = str(cfg.get("trained_tx_ids_path", "")).strip()
    if p == "":
        p = str(cfg.get("pretrained_path", "")).strip()
        if p == "" or (not p.endswith(".pt")):
            raise ValueError("Cannot infer trained_tx_ids_path. Set CONFIG['trained_tx_ids_path'].")
        p = p.replace(".pt", "_trained_tx_ids.npy")

    if not os.path.isfile(p):
        raise FileNotFoundError(f"trained_tx_ids file not found: {p}")

    arr = np.load(p)
    arr = np.asarray(arr).astype(np.int64).ravel()
    if arr.size == 0:
        raise RuntimeError(f"trained_tx_ids file is empty: {p}")

    seen = set()
    out = []
    for x in arr.tolist():
        if int(x) not in seen:
            seen.add(int(x))
            out.append(int(x))
    return np.array(out, dtype=np.int64)

def ids_to_tx_names(tx_list, ids: np.ndarray) -> list:
    txs = []
    n = len(tx_list)
    for i in ids.tolist():
        if not (0 <= int(i) < n):
            raise ValueError(f"trained_tx_id={i} out of range for tx_list length {n}")
        txs.append(tx_list[int(i)])
    return txs

def filter_txs_with_samples(compact_dataset, capture_days, rx_list_for_cfg, equalized, candidate_txs):
    merged = merge_compact_dataset(
        compact_dataset,
        capture_days,
        candidate_txs,
        rx_list_for_cfg,
        equalized=equalized,
    )

    counts = {}
    tx_keep = []
    for i, tx in enumerate(candidate_txs):
        n = int(merged["data"][i].shape[0])
        counts[tx] = n
        if n > 0:
            tx_keep.append(tx)

    return tx_keep, counts

def print_tx_counts(title, counts_dict, max_lines=30):
    items = [(tx, n) for tx, n in counts_dict.items()]
    items.sort(key=lambda x: x[1], reverse=True)
    nonzero = [(tx, n) for tx, n in items if n > 0]
    print(f"\n[{title}] TXs with samples: {len(nonzero)}/{len(items)}")
    for tx, n in nonzero[:max_lines]:
        print(f"  {tx}: {n}")
    if len(nonzero) > max_lines:
        print(f"  ... ({len(nonzero)-max_lines} more)")


# ----------------------- MAIN ----------------------- #
def main():
    cfg = CONFIG

    # ----------------- Deterministic seeding -----------------
    _seed = int(cfg.get("split_seed", 0))
    import random
    random.seed(_seed)
    np.random.seed(_seed)
    torch.manual_seed(_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    print(f"[SEED] All RNGs seeded with {_seed}")

    # ----------------- Load compact dataset -----------------
    compact_dataset = load_compact_pkl_dataset(cfg["dataset_path"], cfg["dataset_name"])
    tx_list = compact_dataset["tx_list"]
    tx_to_int = {tx: i for i, tx in enumerate(tx_list)}  # stable global id
    rx_list = compact_dataset["rx_list"]
    capture_date_list = compact_dataset["capture_date_list"]

    print("Total TX:", len(tx_list), "Total RX:", len(rx_list))
    print("Unique capture dates and counts:")
    print(Counter(capture_date_list))

    rx_list_for_cfg = select_rx_for_config(rx_list, cfg)
    capture_days_for_cfg = select_capture_days_for_config(capture_date_list, cfg)

    # ----------------- TX splits (your logic) -----------------
    enrollment_tx = int(cfg["enrollment_tx"])
    tx_rog = int(cfg["tx_rog"])

    trained_ids = load_trained_tx_ids(cfg)  # global ids
    tx_trained = int(len(trained_ids))
    tx_train_list = ids_to_tx_names(tx_list, trained_ids)

    remaining_tx = [tx for tx in tx_list if tx not in set(tx_train_list)]

    enroll_from_trained = bool(cfg.get("enroll_from_trained", False))

    if enrollment_tx == 0:
        tx_enroll_list = list(tx_train_list)
        remaining_for_rogue = remaining_tx
    elif enroll_from_trained:
        # NEW: pick enrollment_tx TXs randomly from the trained set
        if enrollment_tx > len(tx_train_list):
            raise RuntimeError(f"enroll_from_trained: enrollment_tx={enrollment_tx} > trained TXs={len(tx_train_list)}")
        rng_enroll = np.random.RandomState(int(cfg.get("split_seed", 0)))
        chosen_idx = rng_enroll.choice(len(tx_train_list), size=enrollment_tx, replace=False)
        tx_enroll_list = [tx_train_list[i] for i in sorted(chosen_idx)]
        remaining_for_rogue = remaining_tx  # rogues always from non-trained pool
        print(f"[ENROLL_FROM_TRAINED] Selected {enrollment_tx} TXs from trained set (seed={cfg.get('split_seed', 0)})")
    else:
        if enrollment_tx > len(remaining_tx):
            raise RuntimeError(f"Not enough remaining TXs for enrollment_tx={enrollment_tx}. Remaining={len(remaining_tx)}")
        tx_enroll_list = remaining_tx[:enrollment_tx]
        remaining_for_rogue = [tx for tx in remaining_tx if tx not in set(tx_enroll_list)]

    if tx_rog > len(remaining_for_rogue):
        raise RuntimeError(f"Not enough remaining TXs for tx_rog={tx_rog}. Remaining_for_rogue={len(remaining_for_rogue)}")
    tx_rog_list = remaining_for_rogue[:tx_rog]

    # filter by availability under (day,rx,eq)
    tx_train_list_f, train_counts = filter_txs_with_samples(
        compact_dataset, capture_days_for_cfg, rx_list_for_cfg, cfg["equalized"], tx_train_list
    )
    missing_trained = [t for t in tx_train_list if t not in set(tx_train_list_f)]

    if enrollment_tx == 0:
        if missing_trained:
            raise RuntimeError(f"Some TRAINED/ENROLL TXs have 0 samples for this (day,rx,eq): {missing_trained}")
        tx_train_list = tx_train_list_f
    else:
        if missing_trained:
            print(f"[WARN] {len(missing_trained)} trained TXs have 0 samples under this (day,rx,eq).")
            print(f"       Keeping them only for exclusion (won't be used for enroll/rogue): {missing_trained}")

    tx_enroll_list_f, enroll_counts = filter_txs_with_samples(
        compact_dataset, capture_days_for_cfg, rx_list_for_cfg, cfg["equalized"], tx_enroll_list
    )
    tx_rog_list_f, rog_counts = filter_txs_with_samples(
        compact_dataset, capture_days_for_cfg, rx_list_for_cfg, cfg["equalized"], tx_rog_list
    )

    print_tx_counts("TRAIN_FROM_FILE", train_counts)
    if enroll_from_trained:
        print_tx_counts("ENROLL_FROM_TRAINED", enroll_counts)
    else:
        print_tx_counts("ENROLL_FROM_REMAINING", enroll_counts)
    print_tx_counts("ROGUE_FROM_REMAINING", rog_counts)

    if enrollment_tx == 0 and len(tx_enroll_list_f) != len(tx_enroll_list):
        missing = [t for t in tx_enroll_list if t not in set(tx_enroll_list_f)]
        raise RuntimeError(f"Some ENROLL TXs (trained) have 0 samples for this (day,rx,eq): {missing}")

    if enrollment_tx > 0:
        tx_enroll_list = tx_enroll_list_f
        if len(tx_enroll_list) < enrollment_tx:
            need = enrollment_tx - len(tx_enroll_list)
            if enroll_from_trained:
                # refill from other trained TXs that have samples
                refill_pool = [t for t in tx_train_list if t not in set(tx_enroll_list)]
            else:
                refill_pool = [t for t in remaining_tx if (t not in set(tx_train_list)) and (t not in set(tx_enroll_list))]
            refill_pool_f, _ = filter_txs_with_samples(
                compact_dataset, capture_days_for_cfg, rx_list_for_cfg, cfg["equalized"], refill_pool
            )
            tx_enroll_list += refill_pool_f[:need]
        if len(tx_enroll_list) < enrollment_tx:
            raise RuntimeError(f"Could not obtain {enrollment_tx} ENROLL TXs with samples under (day,rx,eq). Got {len(tx_enroll_list)}")

    tx_rog_list = [t for t in tx_rog_list_f if t not in set(tx_enroll_list)]
    if len(tx_rog_list) < tx_rog:
        need = tx_rog - len(tx_rog_list)
        refill_pool = [t for t in remaining_tx if (t not in set(tx_train_list)) and (t not in set(tx_enroll_list)) and (t not in set(tx_rog_list))]
        refill_pool_f, _ = filter_txs_with_samples(
            compact_dataset, capture_days_for_cfg, rx_list_for_cfg, cfg["equalized"], refill_pool
        )
        tx_rog_list += refill_pool_f[:need]
    if len(tx_rog_list) < tx_rog:
        raise RuntimeError(f"Could not obtain {tx_rog} ROGUE TXs disjoint from ENROLL under (day,rx,eq). Got {len(tx_rog_list)}")

    if set(tx_enroll_list) & set(tx_rog_list):
        raise RuntimeError("BUG: ENROLL and ROGUE share TXs (should be disjoint).")

    print("\n[TX SPLITS FINAL]")
    print("Trained TXs (from file):", tx_train_list)
    print("Enroll TXs:", tx_enroll_list, "(enrollment_tx=0 means enroll==trained)")
    print("Rogue TXs:", tx_rog_list)

    # num_classes = enrollment classes (local labels)
    if enrollment_tx == 0:
        num_classes = len(tx_train_list)
    else:
        num_classes = len(tx_enroll_list)

    # codebook size for this run
    if enrollment_tx > 0:
        cb_size_run = int(cfg["enroll_codebook_size"])
    else:
        cb_size_run = int(cfg["codebook_size"])

    # ----------------- Build model -----------------
    model = VQVAE_IQ_HCF(
        num_embeddings=cfg["num_embeddings"],
        hcf_dim=cfg["hcf_dim"],
        codebook_size=cb_size_run,
        num_classes=num_classes,
        use_quantizer=cfg["use_quantizer"],
        encoder_type=cfg["encoder_type"],
        commitment_loss_weight=cfg["commitment_loss_weight"],
        use_shared_projection=cfg.get("use_shared_projection", False),
    ).to(device)

    # enrollment mode => do not load pretrained quantizer/classifier (you want to re-init and train on enroll)
    if enrollment_tx > 0:
        cfg["load_quantizer"] = False
        cfg["load_classifier"] = False

    if cfg.get("load_pretrained", False):
        print("\n[PRETRAIN] Loading components from:", cfg["pretrained_path"])
        load_components_separately(model, cfg["pretrained_path"], cfg, device)
    else:
        print("\n[WARN] load_pretrained=False. Using random init weights.")

    freeze_components(model, cfg)
    print("[INFO] trainable params:", count_trainable_params(model))

    if not cfg["use_quantizer"] or model.quantizer is None:
        raise RuntimeError("This script requires use_quantizer=True (codeword-only classification).")

    # ----------------- Build ENROLL dataset, split 70/30 -----------------
    enroll_dataset_merged = merge_compact_dataset(
        compact_dataset,
        capture_days_for_cfg,
        tx_enroll_list,
        rx_list_for_cfg,
        equalized=cfg["equalized"],
    )
    sig_enroll_all, y_enroll_all = parse_nodes(enroll_dataset_merged, list(range(len(tx_enroll_list))), seed=0)
    if cfg["target_snr_db"] is not None:
        print(f"\n[SNR] Adding AWGN to ENROLL set to reach target SNR: {cfg['target_snr_db']} dB")
        # add_awgn_eval seeds on (snr, repeat) so each repeat is a distinct noise
        # realisation -- this pipeline is deterministic, so a fixed seed would make
        # every repeat identical and every reported std zero.
        sig_enroll_all = add_awgn_eval(sig_enroll_all, target_snr_db=cfg["target_snr_db"],
                                     repeat_index=int(cfg.get("snr_repeat", 0)), label="ENROLL")
        sig_enroll_all = norm(sig_enroll_all)
        
    print_samples_per_device("ENROLL_ALL", y_enroll_all, tx_enroll_list)
    print_class_counts(y_enroll_all, "ENROLL_ALL (local labels)")

    n_enroll = sig_enroll_all.shape[0]
    init_idx, osr_idx = split_indices_70_30(n_enroll, init_frac=float(cfg["enroll_init_frac"]), seed=int(cfg["split_seed"]))
    sig_enroll_init = sig_enroll_all[init_idx]
    y_enroll_init   = y_enroll_all[init_idx]
    sig_enroll_osr  = sig_enroll_all[osr_idx]
    y_enroll_osr    = y_enroll_all[osr_idx]

    print_samples_per_device("ENROLL_INIT (70%)", y_enroll_init, tx_enroll_list)
    print_samples_per_device("ENROLL_OSR  (30%)", y_enroll_osr,  tx_enroll_list)

    enroll_init_ds = WiSigIQHCFDataset(sig_enroll_init, y_enroll_init, use_hcf=cfg["use_hcf"], encoder_type=cfg["encoder_type"])
    enroll_osr_ds  = WiSigIQHCFDataset(sig_enroll_osr,  y_enroll_osr,  use_hcf=cfg["use_hcf"], encoder_type=cfg["encoder_type"])
    enroll_init_loader = DataLoader(enroll_init_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=False)
    enroll_osr_loader  = DataLoader(enroll_osr_ds,  batch_size=cfg["eval_batch_size"], shuffle=False, drop_last=False)

    # ----------------- Build ROGUE dataset, split DISC vs TEST -----------------
    rogue_dataset_merged = merge_compact_dataset(
        compact_dataset,
        capture_days_for_cfg,
        tx_rog_list,
        rx_list_for_cfg,
        equalized=cfg["equalized"],
    )
    sig_rog_all, y_rog_all = parse_nodes(rogue_dataset_merged, list(range(len(tx_rog_list))), seed=0)
    if cfg["target_snr_db"] is not None:
        print(f"\n[SNR] Adding AWGN to ROGUE set to reach target SNR: {cfg['target_snr_db']} dB")
        # add_awgn_eval seeds on (snr, repeat) so each repeat is a distinct noise
        # realisation -- this pipeline is deterministic, so a fixed seed would make
        # every repeat identical and every reported std zero.
        sig_rog_all = add_awgn_eval(sig_rog_all, target_snr_db=cfg["target_snr_db"],
                                     repeat_index=int(cfg.get("snr_repeat", 0)), label="ROGUE")
        sig_rog_all = norm(sig_rog_all)
        
    print_samples_per_device("ROGUE_ALL", y_rog_all, tx_rog_list)
    print_class_counts(y_rog_all, "ROGUE_ALL (local labels)")

    n_rog = sig_rog_all.shape[0]
    rng = np.random.RandomState(int(cfg.get("rogue_split_seed", 0)))
    perm = rng.permutation(n_rog)
    n_disc = int(np.floor(float(cfg.get("rogue_discovery_frac", 0.5)) * n_rog))
    n_disc = max(1, min(n_rog - 1, n_disc)) if n_rog > 1 else n_rog

    idx_rog_disc = perm[:n_disc]
    idx_rog_test = perm[n_disc:]

    sig_rog_disc = sig_rog_all[idx_rog_disc]
    y_rog_disc   = y_rog_all[idx_rog_disc]
    sig_rog_test = sig_rog_all[idx_rog_test]
    y_rog_test   = y_rog_all[idx_rog_test]

    print(f"[ROGUE] split: discovery={sig_rog_disc.shape[0]} | test={sig_rog_test.shape[0]}")

    rog_ds_disc = WiSigIQHCFDataset(sig_rog_disc, y_rog_disc, use_hcf=cfg["use_hcf"], encoder_type=cfg["encoder_type"])
    rog_ds_test = WiSigIQHCFDataset(sig_rog_test, y_rog_test, use_hcf=cfg["use_hcf"], encoder_type=cfg["encoder_type"])
    rog_loader_disc = DataLoader(rog_ds_disc, batch_size=cfg["eval_batch_size"], shuffle=False, drop_last=False)
    rog_loader_test = DataLoader(rog_ds_test, batch_size=cfg["eval_batch_size"], shuffle=False, drop_last=False)

    # ----------------- Create output directory -----------------
    exp_name = (
        f"{cfg['tag']}"
        f"_snr{cfg['target_snr_db'] if cfg['target_snr_db'] is not None else 'orig'}"
        f"_m{cfg['osr_method']}"
        f"_pool{cfg.get('osr_pool','full')}"
        f"_trained{tx_trained}"
        f"_enroll{enrollment_tx}{'_eft' if enroll_from_trained else ''}"
        f"_rog{tx_rog}"
        f"_cb{cb_size_run}"
        f"_{cfg['codebook_init_method'] if cfg['init_enrol_codebook'] else 'noinit'}"
        f"_{'ft' if cfg['fine_tune_model'] else 'noft'}"
        f"_init{int(cfg['enroll_init_frac']*100)}"
        f"_disc{int(cfg['rogue_discovery_frac']*100)}"
    )
    out_dir = os.path.join(cfg["save_dir"], exp_name)
    os.makedirs(out_dir, exist_ok=True)
    splits = {
    "dataset_name": cfg["dataset_name"],
    "dataset_path": cfg["dataset_path"],
    "equalized": int(cfg["equalized"]),
    "date_mode": cfg["date_mode"],
    "train_day": cfg["train_day"],
    "rx_mode": cfg["rx_mode"],
    "rx_index": int(cfg["rx_index"]),
    "rx_selected": rx_list_for_cfg,
    "capture_days_selected": capture_days_for_cfg,
    "trained": tx_train_list,
    "enroll": tx_enroll_list,
    "rogue": tx_rog_list,
    "enroll_from_trained": enroll_from_trained,
    }
    with open(os.path.join(out_dir, "tx_splits.json"), "w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
    print("[SAVED] tx_splits.json:", os.path.join(out_dir, "tx_splits.json"))

    # ----------------- CODEBOOK INIT from ENROLL_INIT -----------------
    if cfg["init_enrol_codebook"]:
        print("\n[CODEBOOK INIT] Extracting pre-quant latents from ENROLL_INIT (70%)...")
        Z_init = extract_prequant_latents(model, enroll_init_loader, use_hcf=cfg["use_hcf"])
        print("[CODEBOOK INIT] Z_init:", Z_init.shape)

        K = int(model.quantizer.p)
        if Z_init.shape[0] < K:
            raise RuntimeError(f"Not enough init samples ({Z_init.shape[0]}) to init K={K} codewords.")

        method_init = str(cfg["codebook_init_method"]).lower().strip()
        print(f"[CODEBOOK INIT] Building codebook K={K} using '{method_init}' ...")
        if method_init == "kmeans":
            km = KMeans(n_clusters=K, n_init=int(cfg["kmeans_n_init"]), random_state=0)
            km.fit(Z_init)
            C = km.cluster_centers_.astype(np.float32)
        elif method_init == "lbg":
            np.random.seed(0)
            C = lbg_codebook(
                Z_init.astype(np.float32),
                K=K,
                split_eps=float(cfg["lbg_split_eps"]),
                max_iter=int(cfg["lbg_max_iter"]),
                tol=float(cfg["lbg_tol"]),
            ).astype(np.float32)
        else:
            raise ValueError("codebook_init_method must be 'kmeans' or 'lbg'")

        C = C / (np.linalg.norm(C, axis=1, keepdims=True) + 1e-12)
        with torch.no_grad():
            model.quantizer.codebook.weight.data.copy_(torch.from_numpy(C).to(device))
        print("[CODEBOOK INIT] Loaded new codebook into model.quantizer.codebook.weight")
    else:
        print("\n[CODEBOOK INIT] init_enrol_codebook=False -> keeping existing codebook.")

    # ----------------- Fine-tune on ENROLL_INIT (BEFORE augmentation) -----------------
    if cfg["fine_tune_model"]:
        ft_path = os.path.join(out_dir, "finetuned.pt")

        tr2, va2 = split_train_val_from_init(
            n_init=sig_enroll_init.shape[0],
            val_frac=float(cfg["ft_val_frac_within_init"]),
            seed=int(cfg["split_seed"]),
        )
        sig_ft_train = sig_enroll_init[tr2]
        y_ft_train   = y_enroll_init[tr2]
        sig_ft_val   = sig_enroll_init[va2]
        y_ft_val     = y_enroll_init[va2]

        ft_train_ds = WiSigIQHCFDataset(sig_ft_train, y_ft_train, use_hcf=cfg["use_hcf"], encoder_type=cfg["encoder_type"])
        ft_val_ds   = WiSigIQHCFDataset(sig_ft_val,   y_ft_val,   use_hcf=cfg["use_hcf"], encoder_type=cfg["encoder_type"])
        ft_train_loader = DataLoader(ft_train_ds, batch_size=cfg["batch_size"], shuffle=True, drop_last=False)
        ft_val_loader   = DataLoader(ft_val_ds,   batch_size=cfg["batch_size"], shuffle=False, drop_last=False)

        print("\n[FINE-TUNE] supervised fine-tune (CE + qloss) on ENROLL_INIT (70%)")
        cls_w = compute_class_weights_from_labels(y_ft_train, n_classes=num_classes)
        model = train_model_supervised(
            model=model,
            train_loader=ft_train_loader,
            val_loader=ft_val_loader,
            cls_weights=cls_w,
            epochs=int(cfg["epochs"]),
            patience=int(cfg["patience"]),
            lr=float(cfg["lr"]),
            weight_decay=float(cfg["weight_decay"]),
            save_path=ft_path,
            use_early_stopping=bool(cfg["use_early_stopping"]),
        )
        print("[FINE-TUNE] Done. Best checkpoint saved to:", ft_path)
    else:
        print("\n[FINE-TUNE] fine_tune_model=False -> skipping.")

    # ----------------- Label ORIGINAL codewords via classifier (ONE TIME) -----------------
    # (After this, we will never use classifier for inference; only codeword labels.)
    codeword_labels = label_original_codewords_with_classifier(model)
    print(f"\n[CODEWORD] Labeled ORIGINAL codewords via classifier: P0={codeword_labels.shape[0]} unique={len(set(codeword_labels.tolist()))}")
    np.save(os.path.join(out_dir, "codeword_labels_original.npy"), codeword_labels)

    # Snapshot PRE-augmentation codebook + labels
    codebook_pre_aug = model.quantizer.codebook.weight.detach().cpu().float().numpy().copy()
    codeword_labels_pre_aug = codeword_labels.copy()
    np.save(os.path.join(out_dir, "codebook_pre_aug.npy"), codebook_pre_aug)
    np.save(os.path.join(out_dir, "codeword_labels_pre_aug.npy"), codeword_labels_pre_aug)


    # ----------------- Extract latents for ENROLL_OSR and ROGUE_DISC/TEST -----------------
    eps = float(cfg["distance_eps"])
    codebook = model.quantizer.codebook.weight.detach().cpu().float().numpy()

    print("\n[EMBED] Extracting ENROLL_OSR latents...")
    Z_enroll_osr = extract_prequant_latents(model, enroll_osr_loader, use_hcf=cfg["use_hcf"])
    print("[EMBED] Z_enroll_osr:", Z_enroll_osr.shape)

    # >>> ADD THIS: close-set (known-only) accuracy BEFORE augmentation (codeword-only)
    yhat_enroll_pre, _, _ = predict_by_codewords(Z_enroll_osr, codebook_pre_aug, codeword_labels_pre_aug)
    closeset_acc_pre = float(np.mean(yhat_enroll_pre == y_enroll_osr)) if y_enroll_osr.size else float("nan")
    frac_pred_cluster_pre = float(np.mean(yhat_enroll_pre >= num_classes)) if yhat_enroll_pre.size else float("nan")
    print(f"[CLOSESET PRE-AUG | ENROLL_OSR] acc={closeset_acc_pre:.3%}  (pred>=num_classes fraction={frac_pred_cluster_pre:.3%})")

    print("[EMBED] Extracting ROGUE_DISC/TEST latents...")
    Z_rog_disc = extract_prequant_latents(model, rog_loader_disc, use_hcf=cfg["use_hcf"])
    Z_rog_test = extract_prequant_latents(model, rog_loader_test, use_hcf=cfg["use_hcf"])
    print("[EMBED] Z_rog_disc:", Z_rog_disc.shape, "Z_rog_test:", Z_rog_test.shape)

    # ----------------- Build OSR/NCD pool = ENROLL_OSR + ROGUE_DISC ONLY -----------------
    pool_mode = str(cfg.get("osr_pool", "full")).lower().strip()
    if pool_mode not in ("full", "balanced"):
        raise ValueError("osr_pool must be 'full' or 'balanced'")

    # For balancing, use labels (local) for each side
    if pool_mode == "balanced" and bool(cfg.get("balance_osr", True)):
        idx_leg, idx_rog = balance_legit_rogue(
            y_legit=y_enroll_osr,
            y_rogue=y_rog_disc,
            mode=str(cfg.get("balance_mode", "global")),
            seed=int(cfg.get("balance_seed", 0)),
            cap_per_device=int(cfg.get("balance_per_device_cap", 0)),
        )
        print(f"\n[POOL] BALANCED (OSR/NCD pool): using N={idx_leg.size} per side (ENROLL_OSR vs ROGUE_DISC)")
        Z_leg_pool = Z_enroll_osr[idx_leg]
        y_leg_pool = y_enroll_osr[idx_leg]
        Z_rog_pool = Z_rog_disc[idx_rog]
        y_rog_pool = y_rog_disc[idx_rog]
    else:
        print("\n[POOL] FULL (OSR/NCD pool): using all ENROLL_OSR + all ROGUE_DISC")
        Z_leg_pool = Z_enroll_osr
        y_leg_pool = y_enroll_osr
        Z_rog_pool = Z_rog_disc
        y_rog_pool = y_rog_disc

    print_samples_per_device("POOL_LEGIT (ENROLL_OSR)", y_leg_pool, tx_enroll_list)
    print_samples_per_device("POOL_ROGUE (ROGUE_DISC)", y_rog_pool, tx_rog_list)

    # global tx ids + source tags for reporting
    txid_leg = np.array([tx_to_int[tx_enroll_list[int(k)]] for k in y_leg_pool], dtype=np.int64)
    txid_rog = np.array([tx_to_int[tx_rog_list[int(k)]] for k in y_rog_pool], dtype=np.int64)

    source_leg = np.array(["enroll"] * Z_leg_pool.shape[0], dtype=object)
    source_rog = np.array(["rogue"]  * Z_rog_pool.shape[0], dtype=object)

    Z_pool      = np.concatenate([Z_leg_pool, Z_rog_pool], axis=0)
    txid_pool   = np.concatenate([txid_leg, txid_rog], axis=0)
    source_pool = np.concatenate([source_leg, source_rog], axis=0)

    y_true_pool = np.concatenate([
        np.zeros(Z_leg_pool.shape[0], dtype=np.int32),
        np.ones (Z_rog_pool.shape[0], dtype=np.int32)
    ], axis=0)

    # ---------------- OSR on pool (ONE method) ----------------
    method = str(cfg.get("osr_method", "dbscan")).lower().strip()
    if method not in ("dbscan", "max", "entropy"):
        raise ValueError("osr_method must be 'dbscan' | 'max' | 'entropy'")

    scores_pool = None
    osr_meta = {"method": method, "pool": pool_mode, "pool_contents": "ENROLL_OSR + ROGUE_DISC (NOT ROGUE_TEST)"}
    dbscan_meta = None
    ncd_result = None

    fpr = None
    tpr = None
    auc_val = None
    thr_used = None
    tune_res = None
    db = None

    Z_enroll_init = extract_prequant_latents(model, enroll_init_loader, use_hcf=cfg["use_hcf"])

    if method in ("max", "entropy"):
        print(f"\n[OSR] Using invdist-based scoring on POOL: {method.upper()}")
        inv_pool = compute_invdist_vectors(Z_pool, codebook, eps=eps)
        smax, sent = osr_scores_from_invdist(inv_pool)
        scores_pool = smax if method == "max" else sent

        auc_val, orient, thr_roc, (fpr, tpr, roc_thr), other_auc = roc_auc_and_best_threshold(y_true_pool, scores_pool)
        s_used = scores_pool if orient == "scores" else -scores_pool
        y_pred_pool = (s_used >= thr_roc).astype(np.int32)

        thr_used = float(thr_roc)
        osr_meta.update({
            "auc_best": float(auc_val),
            "auc_other": float(other_auc),
            "orientation": orient,
            "thr_roc": float(thr_used),
        })

    else:
        print("\n[OSR] Using DBSCAN minDistToCore scoring (tuned on ENROLL_INIT known-only)")
        mode = str(cfg.get("dbscan_mode", "latent")).lower().strip()
        if mode not in ("latent", "entropy"):
            raise ValueError("dbscan_mode must be 'latent' or 'entropy'")

        if mode == "latent":
            X_known = Z_enroll_init
            X_pool  = Z_pool
        else:
            inv_known = compute_invdist_vectors(Z_enroll_init, codebook, eps=eps)
            _, ent_known = osr_scores_from_invdist(inv_known)
            X_known = ent_known.reshape(-1, 1)

            inv_pool = compute_invdist_vectors(Z_pool, codebook, eps=eps)
            _, ent_pool = osr_scores_from_invdist(inv_pool)
            X_pool = ent_pool.reshape(-1, 1)

        tune_res = tune_dbscan_known_only(
            X_known=X_known,
            standardize=bool(cfg.get("dbscan_standardize", False)),
            val_frac=float(cfg.get("dbscan_val_frac", 0.2)),
            seed=int(cfg.get("split_seed", 0)),
            min_samples_grid=tuple(int(x) for x in cfg.get("dbscan_min_samples_grid", [5, 10, 15])),
            eps_quantiles=tuple(float(q) for q in cfg.get("dbscan_eps_quantiles", [0.9, 0.95, 0.99])),
            target_reject=float(cfg.get("dbscan_target_reject", 0.01)),
            min_coverage=float(cfg.get("dbscan_min_coverage", 0.60)),
            alpha=float(cfg.get("dbscan_alpha", 2.0)),
            beta=float(cfg.get("dbscan_beta", 0.5)),
            relax_if_fail=bool(cfg.get("dbscan_relax_if_fail", True)),
        )
        best_params = tune_res.best_params
        print("[DBSCAN] Best params:", best_params)

        db = fit_dbscan_on_known(X_known=X_known, best_params=best_params, scaler=tune_res.scaler)

        if tune_res.scaler is not None:
            X_pool_s = tune_res.scaler.transform(X_pool)
        else:
            X_pool_s = X_pool

        scores_pool = min_dist_to_cores(db, X_pool_s).astype(np.float32)

        # threshold selection
        thr_mode = str(cfg.get("dbscan_thr_mode", "eps")).lower().strip()
        if thr_mode not in ("eps", "kfold_calib"):
            raise ValueError("dbscan_thr_mode must be 'eps' or 'kfold_calib'")

        if thr_mode == "eps":
            thr_used = float(best_params["eps"])
            thr_note = "eps"
            thr_folds = None
        else:
            K = int(cfg.get("kfold_calib_K", 10))
            r = float(cfg.get("calib_reject_rate", 0.05))
            kfold_seed = int(cfg.get("split_seed", 0)) + 777
            thr_used, thr_folds = kfold_calibrate_threshold_known_only(
                X_known=X_known,
                best_params=best_params,
                scaler=tune_res.scaler,
                K=K,
                reject_rate=r,
                seed=kfold_seed,
            )
            thr_note = f"kfold_calib(K={K}, r={r})"

        # unknown if score > thr
        y_pred_pool = (scores_pool > float(thr_used)).astype(np.int32)

        # AUC for plotting/reporting
        auc_val, orient, thr_tmp, (fpr, tpr, roc_thr), other_auc = roc_auc_and_best_threshold(y_true_pool, scores_pool)

        dbscan_meta = {
            "mode": mode,
            "best_params": best_params,
            "n_tried": int(len(tune_res.tried)),
            "thr_mode": thr_mode,
        }
        if thr_mode == "kfold_calib":
            dbscan_meta["kfold_calib_K"] = int(cfg.get("kfold_calib_K", 10))
            dbscan_meta["calib_reject_rate"] = float(cfg.get("calib_reject_rate", 0.05))
            dbscan_meta["thr_folds"] = thr_folds

        osr_meta.update({
            "auc_best": float(auc_val),
            "auc_other": float(other_auc),
            "orientation_for_plot": orient,
            "threshold_rule": thr_note,
            "threshold_used": float(thr_used),
        })

    cm = osr_confusion_and_acc(y_true_pool, y_pred_pool)

    print("\n========== OSR RESULTS (POOL = ENROLL_OSR + ROGUE_DISC) ==========")
    print(f"[OSR] method={method} pool={pool_mode}  N_legit={int((y_true_pool==0).sum())}  N_rogue={int((y_true_pool==1).sum())}")
    print(f"[OSR] TP={cm['TP']} FP={cm['FP']} TN={cm['TN']} FN={cm['FN']}  acc={cm['acc']:.3%}")
    if auc_val is not None:
        print(f"[OSR] AUC(best)={osr_meta['auc_best']:.4f} (other={osr_meta['auc_other']:.4f})")
    if method == "dbscan":
        if str(cfg.get("dbscan_thr_mode", "eps")).lower().strip() == "eps":
            print(f"[OSR] threshold: eps={thr_used:.6g} (unknown if score>eps)")
        else:
            print(f"[OSR] threshold: kfold-calib thr={thr_used:.6g} (unknown if score>thr)")
    else:
        print(f"[OSR] threshold: roc(YoudenJ)={thr_used:.6g}")

    # ---------------- NCD: cluster predicted-rogue from POOL ----------------
    cluster_to_rogue_map = {}  # (cluster_label_global -> rogue_local_id majority), from DISCOVERY
    if bool(cfg.get("enable_ncd", True)):
        print("\n========== NCD (cluster predicted-rogue from OSR POOL) ==========")
        idx_pred_rogue = np.where(y_pred_pool == 1)[0]
        Z_pred_rogue = Z_pool[idx_pred_rogue]
        txid_pred_rogue = txid_pool[idx_pred_rogue]
        source_pred_rogue = source_pool[idx_pred_rogue]

        n_pred = int(Z_pred_rogue.shape[0])
        n_true_rog = int(np.sum(source_pred_rogue == "rogue"))
        n_fp_enroll = int(np.sum(source_pred_rogue == "enroll"))
        print(f"[NCD] Pool size={Z_pool.shape[0]}  predicted-rogue={n_pred}")
        print(f"[NCD] predicted-rogue composition: true-rogue={n_true_rog}  enroll-FP={n_fp_enroll}")

        if n_pred == 0:
            ncd_result = {
                "pool_used": pool_mode,
                "n_pred_rogue": 0,
                "n_clusters": 0,
                "n_noise": 0,
                "labels": [],
                "clusters": [],
                "note": "No predicted-rogue samples -> nothing to cluster."
            }
        else:
            # NCD on latent
            X_ncd = Z_pred_rogue
            ncd_clustering = str(cfg.get("ncd_clustering_method", "dbscan")).lower().strip()
            osr_weights_pred_rogue = None  # set by OSR-weighted HDBSCAN path if enabled

            if ncd_clustering == "hdbscan":
                # ---- HDBSCAN path: tunes on known set, then clusters pred-rogue ----
                scaler_mode = str(cfg.get("ncd_scaler_mode", "fit_on_pred_rogue")).lower().strip()
                X_ncd_s = X_ncd
                ncd_scaler_used = "none"
                if scaler_mode == "fit_on_pred_rogue":
                    if X_ncd.shape[0] >= 10:
                        sc = StandardScaler()
                        X_ncd_s = sc.fit_transform(X_ncd)
                        ncd_scaler_used = "fit_on_pred_rogue"
                    else:
                        ncd_scaler_used = "none (too few samples)"
                elif scaler_mode == "reuse_dbscan_scaler":
                    if method == "dbscan" and tune_res is not None and tune_res.scaler is not None and dbscan_meta and dbscan_meta.get("mode") == "latent":
                        X_ncd_s = tune_res.scaler.transform(X_ncd)
                        ncd_scaler_used = "reuse_dbscan_scaler"
                    else:
                        ncd_scaler_used = "none (reuse failed)"

                # Known latents for tuning (same space as NCD data)
                Z_known_for_tune = Z_enroll_init
                if ncd_scaler_used == "fit_on_pred_rogue":
                    Z_known_for_tune = sc.transform(Z_enroll_init)
                elif ncd_scaler_used == "reuse_dbscan_scaler":
                    Z_known_for_tune = tune_res.scaler.transform(Z_enroll_init)

                # ---- OSR-weighted duplication branch ----
                osr_weighted = bool(cfg.get("use_osr_weighted_hdbscan", False))
                osr_weights_pred_rogue = None  # will be set if weighted

                if osr_weighted:
                    print("\n[NCD-HDBSCAN] OSR-weighted duplication ENABLED")
                    osr_scores_pred_rogue = scores_pool[idx_pred_rogue]
                    X_rep, rep_orig_idx, rep_counts, osr_weights_pred_rogue = osr_weighted_replicate(
                        X_open=X_ncd_s,
                        osr_scores=osr_scores_pred_rogue,
                        cfg=cfg,
                    )
                    # also replicate metadata for run_ncd_hdbscan
                    txid_rep = np.repeat(txid_pred_rogue, rep_counts)
                    source_rep = np.repeat(source_pred_rogue, rep_counts)

                    ncd_result = run_ncd_hdbscan_on_predicted_rogue(
                        Z_pred_rogue=X_rep,
                        true_tx_ids_pred_rogue=txid_rep,
                        sources_pred_rogue=source_rep,
                        Z_known=Z_known_for_tune,
                        cfg=cfg,
                    )

                    # project labels back to original points via majority vote
                    labels_rep = np.array(ncd_result["labels"], dtype=int)
                    labels_orig = _majority_vote_project_labels(labels_rep, rep_orig_idx, n_original=X_ncd_s.shape[0])
                    ncd_result["labels"] = labels_orig.tolist()

                    # recompute summary stats on original points
                    non_noise_orig = (labels_orig != -1)
                    n_clusters_orig = int(len(set(labels_orig)) - (1 if -1 in labels_orig else 0))
                    n_noise_orig = int(np.sum(labels_orig == -1))
                    ncd_result["n_clusters"] = n_clusters_orig
                    ncd_result["n_noise"] = n_noise_orig
                    ncd_result["n_pred_rogue"] = int(X_ncd_s.shape[0])
                    ncd_result["coverage_non_noise"] = float(np.mean(non_noise_orig))

                    # recompute cluster summary on original points
                    ncd_result["clusters"] = _dbscan_cluster_summary(labels_orig, txid_pred_rogue, source_pred_rogue)

                    # recompute ARI/NMI on original points
                    idx_true_rogue_orig = np.where((source_pred_rogue == "rogue") & (labels_orig != -1))[0]
                    if idx_true_rogue_orig.size >= 10:
                        ncd_result["ari_true_rogue"] = float(adjusted_rand_score(
                            txid_pred_rogue[idx_true_rogue_orig], labels_orig[idx_true_rogue_orig]))
                        ncd_result["nmi_true_rogue"] = float(normalized_mutual_info_score(
                            txid_pred_rogue[idx_true_rogue_orig], labels_orig[idx_true_rogue_orig]))

                    # add replication diagnostics to result
                    ncd_result["osr_weighted_hdbscan"] = True
                    ncd_result["replication_stats"] = {
                        "original_count": int(X_ncd_s.shape[0]),
                        "replicated_count": int(X_rep.shape[0]),
                        "avg_factor": float(X_rep.shape[0] / max(1, X_ncd_s.shape[0])),
                        "rep_min": int(rep_counts.min()),
                        "rep_max": int(rep_counts.max()),
                        "rep_mean": float(rep_counts.mean()),
                    }

                    # per-cluster weight stats
                    for cinfo in ncd_result["clusters"]:
                        c = cinfo["cluster"]
                        idx_c = np.where(labels_orig == c)[0]
                        cinfo["mean_osr_weight"] = float(osr_weights_pred_rogue[idx_c].mean())
                        cinfo["median_osr_weight"] = float(np.median(osr_weights_pred_rogue[idx_c]))

                    print(f"[NCD-HDBSCAN] After projection: {n_clusters_orig} clusters, {n_noise_orig} noise (original points)")
                else:
                    ncd_result = run_ncd_hdbscan_on_predicted_rogue(
                        Z_pred_rogue=X_ncd_s,
                        true_tx_ids_pred_rogue=txid_pred_rogue,
                        sources_pred_rogue=source_pred_rogue,
                        Z_known=Z_known_for_tune,
                        cfg=cfg,
                    )

                ncd_result["pool_used"] = pool_mode
                ncd_result["ncd_scaler_used"] = ncd_scaler_used

                try:
                    import visualize_tsne
                    import sys
                    visualize_tsne.generate_comparison_plots(
                        cfg=cfg,
                        Z_known=Z_known_for_tune,
                        Z_pred_rogue=X_ncd_s,
                        true_tx_ids_pred_rogue=txid_pred_rogue,
                        sources_pred_rogue=source_pred_rogue,
                        osr_scores_open=scores_pool[idx_pred_rogue],
                        out_dir=out_dir,
                        gcd_vqvae_module=sys.modules[__name__]
                    )
                except Exception as e:
                    import traceback
                    traceback.print_exc()
                    print(f"[TSNE] Visualizer failed: {e}")

            else:
                # ---- DBSCAN path ----
                scaler_mode = str(cfg.get("ncd_scaler_mode", "fit_on_pred_rogue")).lower().strip()
                X_ncd_s = X_ncd
                ncd_scaler_used = "none"
                sc = None

                if scaler_mode == "reuse_dbscan_scaler":
                    if method == "dbscan" and tune_res is not None and tune_res.scaler is not None and dbscan_meta and dbscan_meta.get("mode") == "latent":
                        X_ncd_s = tune_res.scaler.transform(X_ncd)
                        ncd_scaler_used = "reuse_dbscan_scaler"
                    else:
                        ncd_scaler_used = "none (reuse failed)"
                elif scaler_mode == "fit_on_pred_rogue":
                    if X_ncd.shape[0] >= 10:
                        sc = StandardScaler()
                        X_ncd_s = sc.fit_transform(X_ncd)
                        ncd_scaler_used = "fit_on_pred_rogue"
                    else:
                        ncd_scaler_used = "none (too few samples)"

                ms_ncd = int(cfg.get("ncd_min_samples", 0))
                if ms_ncd <= 0:
                    if method == "dbscan" and dbscan_meta and "best_params" in dbscan_meta:
                        ms_ncd = int(dbscan_meta["best_params"]["min_samples"])
                    else:
                        ms_ncd = 10

                eps_strategy = str(cfg.get("ncd_eps_strategy", "kdist_quantile")).lower().strip()
                eps_quantiles = cfg.get("ncd_eps_quantiles", [0.95])
                reuse_eps = None
                if method == "dbscan" and dbscan_meta and "best_params" in dbscan_meta:
                    reuse_eps = float(dbscan_meta["best_params"]["eps"])

                ncd_result = run_ncd_dbscan_on_predicted_rogue(
                    Z_pred_rogue=X_ncd_s,
                    true_tx_ids_pred_rogue=txid_pred_rogue,
                    sources_pred_rogue=source_pred_rogue,
                    min_samples=ms_ncd,
                    eps_strategy=eps_strategy,
                    eps_candidates_quantiles=eps_quantiles,
                    reuse_eps=reuse_eps,
                )
                ncd_result["pool_used"] = pool_mode
                ncd_result["ncd_scaler_used"] = ncd_scaler_used

            labels_ncd_arr = np.array(ncd_result["labels"], dtype=int)

            # ---------------- CODEBOOK AUGMENTATION + LABELS ----------------
            # new codeword labels are (num_classes + cluster_id) to avoid collision with enroll labels
            if bool(cfg.get("augment_codebook_from_clusters", True)):
                cb_orig = int(model.quantizer.p)
                ratio = float(cb_orig) / float(max(1, len(tx_enroll_list)))
                K_per_cluster_target = _closest_power_of_two(ratio)

                print(f"[CB-AUG] cb_orig={cb_orig}, n_enroll_txs={len(tx_enroll_list)}, ratio={ratio:.3f} -> K_per_cluster_target={K_per_cluster_target}")

                use_scaled = bool(cfg.get("augment_use_scaled_points", False))
                Z_for_codewords = X_ncd_s if use_scaled else Z_pred_rogue

                new_codewords_all = []
                new_labels_all = []
                uniq_clusters = sorted([c for c in np.unique(labels_ncd_arr) if c != -1])

                for c in uniq_clusters:
                    idx_c = np.where(labels_ncd_arr == c)[0]
                    Xc = Z_for_codewords[idx_c]
                    Nc = int(Xc.shape[0])
                    if Nc < 2:
                        continue



                    if Nc < K_per_cluster_target:
                        Kc = _floor_power_of_two(Nc)
                    else:
                        Kc = int(K_per_cluster_target)

                    if Kc < 1 or Nc < Kc:
                        continue

                    Cc = lbg_codebook(
                        Xc.astype(np.float32),
                        K=Kc,
                        split_eps=float(cfg.get("lbg_split_eps", 1e-2)),
                        max_iter=int(cfg.get("lbg_max_iter", 50)),
                        tol=float(cfg.get("lbg_tol", 1e-5)),
                    ).astype(np.float32)

                    Cc = Cc / (np.linalg.norm(Cc, axis=1, keepdims=True) + 1e-12)

                    # label offset:
                    cluster_label_global = int(num_classes + c)
                    Lc = np.full((Kc,), cluster_label_global, dtype=np.int64)

                    new_codewords_all.append(Cc)
                    new_labels_all.append(Lc)
                    print(f"[CB-AUG] cluster={c} Nc={Nc} Kc={Kc} -> added {Kc} codewords with label={cluster_label_global}")

                if len(new_codewords_all) > 0:
                    C_new = np.concatenate(new_codewords_all, axis=0).astype(np.float32)
                    L_new = np.concatenate(new_labels_all, axis=0).astype(np.int64)

                    codebook, codeword_labels = append_codewords_and_labels(
                        model=model,
                        codeword_labels=codeword_labels,
                        new_C=C_new,
                        new_L=L_new,
                        device=device
                    )

                    np.save(os.path.join(out_dir, "codebook_augmented.npy"), codebook)
                    np.save(os.path.join(out_dir, "codeword_labels.npy"), codeword_labels)
                    print(f"[CB-AUG] Saved augmented codebook + labels in: {out_dir}")
                else:
                    print("[CB-AUG] No clusters produced codewords (nothing appended).")

            # ---------------- POST-AUG OSR (RECALIBRATE DBSCAN) ----------------
            tune_res_post_aug = None
            db_post_aug = None
            thr_post_aug = None
            
            if bool(cfg.get("run_osr_post_aug", False)) and method == "dbscan":
                print("\n[POST-AUG OSR] Re-tuning DBSCAN on updated known set...")
                Z_known_post = [Z_enroll_init]
                
                # add discovered clusters
                Z_known_post.append(Z_pred_rogue[labels_ncd_arr != -1])
                
                # add discovered noise?
                if bool(cfg.get("include_ncd_noise_in_recalibration", False)):
                    Z_known_post.append(Z_pred_rogue[labels_ncd_arr == -1])
                    
                Z_known_post = np.concatenate(Z_known_post, axis=0)
                
                # If mode is entropy, we have to convert to entropy first!
                dbscan_mode = str(cfg.get("dbscan_mode", "latent")).lower().strip()
                if dbscan_mode == "latent":
                    X_known_post = Z_known_post
                else:
                    inv_known_post = compute_invdist_vectors(Z_known_post, codebook, eps=eps)
                    _, ent_known_post = osr_scores_from_invdist(inv_known_post)
                    X_known_post = ent_known_post.reshape(-1, 1)

                tune_res_post_aug = tune_dbscan_known_only(
                    X_known=X_known_post,
                    standardize=bool(cfg.get("dbscan_standardize", False)),
                    val_frac=float(cfg.get("dbscan_val_frac", 0.2)),
                    seed=int(cfg.get("split_seed", 0)),
                    min_samples_grid=tuple(int(x) for x in cfg.get("dbscan_min_samples_grid", [5, 10, 15])),
                    eps_quantiles=tuple(float(q) for q in cfg.get("dbscan_eps_quantiles", [0.9, 0.95, 0.99])),
                    target_reject=float(cfg.get("dbscan_target_reject", 0.01)),
                    min_coverage=float(cfg.get("dbscan_min_coverage", 0.60)),
                    alpha=float(cfg.get("dbscan_alpha", 2.0)),
                    beta=float(cfg.get("dbscan_beta", 0.5)),
                    relax_if_fail=bool(cfg.get("dbscan_relax_if_fail", True)),
                )
                print(f"[POST-AUG OSR] New DBSCAN Best params: {tune_res_post_aug.best_params}")
                
                db_post_aug = fit_dbscan_on_known(X_known=X_known_post, best_params=tune_res_post_aug.best_params, scaler=tune_res_post_aug.scaler)
                
                # Calibrate threshold
                thr_mode_post = str(cfg.get("dbscan_thr_mode", "eps")).lower().strip()
                if thr_mode_post == "eps":
                    thr_post_aug = float(tune_res_post_aug.best_params["eps"])
                else:
                    K_calib = int(cfg.get("kfold_calib_K", 10))
                    r_calib = float(cfg.get("calib_reject_rate", 0.05))
                    kfold_seed = int(cfg.get("split_seed", 0)) + 777
                    thr_post_aug, _ = kfold_calibrate_threshold_known_only(
                        X_known=X_known_post,
                        best_params=tune_res_post_aug.best_params,
                        scaler=tune_res_post_aug.scaler,
                        K=K_calib,
                        reject_rate=r_calib,
                        seed=kfold_seed,
                    )
                print(f"[POST-AUG OSR] Threshold calibrated: {thr_post_aug}")

            # ---------------- Build cluster->rogue mapping using ROGUE_DISC only ----------------
            # We want mapping for labels >= num_classes.
            # Build it from the predicted-rogue points that are true rogue (source=="rogue").
            # The 'true label' here will be rogue LOCAL id; we can compute it only for DISC because we have y_rog_disc.
            #
            # But our ncd_result cluster summaries use GLOBAL txid. We'll map using GLOBAL txid -> rogue_local if possible.
            #
            # We'll compute: cluster_id -> majority GLOBAL txid among (source=="rogue") points in that cluster,
            # then translate GLOBAL txid to rogue_local via tx_rog_list.
            rogue_tx_global_to_local = {tx_to_int[tx_rog_list[i]]: i for i in range(len(tx_rog_list))}

            labels_ncd_arr = np.array(ncd_result["labels"], dtype=int)
            uniq_clusters = sorted([c for c in np.unique(labels_ncd_arr) if c != -1])
            for c in uniq_clusters:
                idx_c = np.where(labels_ncd_arr == c)[0]
                idx_c_rog = idx_c[source_pred_rogue[idx_c] == "rogue"]
                if idx_c_rog.size == 0:
                    continue
                # majority global tx among rogue points in this cluster
                tx_counts = Counter(txid_pred_rogue[idx_c_rog].tolist())
                maj_global_tx, _ = tx_counts.most_common(1)[0]
                maj_global_tx = int(maj_global_tx)
                if maj_global_tx in rogue_tx_global_to_local:
                    cluster_label_global = int(num_classes + c)
                    cluster_to_rogue_map[cluster_label_global] = int(rogue_tx_global_to_local[maj_global_tx])

            # Weighted Purity & ARI/NMI calibration
            non_noise_mask = (labels_ncd_arr != -1)
            if np.any(non_noise_mask):
                y_ncd_nonnoise = labels_ncd_arr[non_noise_mask]
                tx_ncd_nonnoise = txid_pred_rogue[non_noise_mask] # true TX IDs
                
                # Weighted Purity
                correct_purity = 0
                for cid in np.unique(y_ncd_nonnoise):
                    c_mask = (y_ncd_nonnoise == cid)
                    dom_count = Counter(tx_ncd_nonnoise[c_mask].tolist()).most_common(1)[0][1]
                    correct_purity += dom_count
                w_purity = correct_purity / len(y_ncd_nonnoise)
                ncd_result["weighted_purity"] = float(w_purity)
                print(f"[NCD] Overall Weighted Purity: {w_purity:.4f}")

            # print NCD summary
            enroll_mask = (source_pred_rogue == "enroll")
            rogue_mask  = (source_pred_rogue == "rogue")

            n_enroll_noise = int(np.sum(enroll_mask & (labels_ncd_arr == -1)))
            n_enroll_clustered = int(np.sum(enroll_mask & (labels_ncd_arr != -1)))
            n_rogue_noise = int(np.sum(rogue_mask & (labels_ncd_arr == -1)))
            n_rogue_clustered = int(np.sum(rogue_mask & (labels_ncd_arr != -1)))

            ncd_result["leakage"] = {
                "enroll_pred_rogue_clustered": n_enroll_clustered,
                "enroll_pred_rogue_noise": n_enroll_noise,
                "rogue_pred_rogue_clustered": n_rogue_clustered,
                "rogue_pred_rogue_noise": n_rogue_noise,
            }

            # Print NCD method-specific params
            ncd_method_used = ncd_result.get("ncd_clustering_method", "dbscan")
            if ncd_method_used == "hdbscan":
                print(f"[NCD] method=HDBSCAN  min_cluster_size={ncd_result.get('min_cluster_size')}  min_samples={ncd_result.get('min_samples')}  (tuning tried {ncd_result.get('tuning_n_tried', '?')} configs)")
            else:
                print(f"[NCD] method=DBSCAN  Chosen eps={ncd_result.get('chosen_eps')}  min_samples={ncd_result.get('min_samples')}")
            print(f"[NCD] Discovered clusters={ncd_result['n_clusters']} (noise points={ncd_result['n_noise']})")
            if ncd_result.get("ari_true_rogue") is not None:
                print(f"[NCD] ARI (true-rogue subset, non-noise): {ncd_result['ari_true_rogue']:.4f}")
            if ncd_result.get("nmi_true_rogue") is not None:
                print(f"[NCD] NMI (true-rogue subset, non-noise): {ncd_result['nmi_true_rogue']:.4f}")

            print(f"[NCD] legit leakage among predicted-rogue: clustered={n_enroll_clustered}, noise={n_enroll_noise}")
            print(f"[NCD] true rogue among predicted-rogue:     clustered={n_rogue_clustered}, noise={n_rogue_noise}")

            print("\n[NCD] Cluster summaries (cluster, size, majority_tx, purity, true_rogue, enrollFP, top5):")
            for row in sorted(ncd_result["clusters"], key=lambda r: r["size"], reverse=True):
                print(
                    f"  c={row['cluster']:>3d}  n={row['size']:>5d}  "
                    f"maj_tx={row['majority_tx']}  purity={row['purity']:.3f}  "
                    f"rogue={row['n_true_rogue']}  enrollFP={row['n_falsepos_enroll']}  "
                    f"top5={row['top5']}"
                )

    # ----------------- Save OSR pool artifacts -----------------
    np.save(os.path.join(out_dir, "labels_osr_pool.npy"), y_true_pool)
    np.save(os.path.join(out_dir, f"scores_{method}_pool.npy"), scores_pool)

    if fpr is not None and tpr is not None and auc_val is not None:
        save_roc_plot(fpr, tpr, float(auc_val), os.path.join(out_dir, f"roc_{method}_pool.png"), f"OSR ROC (POOL) - {method}")

    # Save NCD
    if ncd_result is not None:
        with open(os.path.join(out_dir, "ncd_summary.json"), "w", encoding="utf-8") as f:
            json.dump(ncd_result, f, indent=2)

        csv_path = os.path.join(out_dir, "ncd_clusters.csv")
        with open(csv_path, "w", encoding="utf-8") as f:
            f.write("cluster,size,majority_tx,majority_count,purity,n_true_rogue,n_falsepos_enroll,top5\n")
            for r in ncd_result.get("clusters", []):
                f.write(
                    f"{r['cluster']},{r['size']},{r['majority_tx']},{r['majority_count']},{r['purity']:.6f},"
                    f"{r['n_true_rogue']},{r['n_falsepos_enroll']},\"{r['top5']}\"\n"
                )

    with open(os.path.join(out_dir, "cluster_to_rogue_map.json"), "w", encoding="utf-8") as f:
        json.dump(cluster_to_rogue_map, f, indent=2)
    print("[SAVED] cluster_to_rogue_map.json:", os.path.join(out_dir, "cluster_to_rogue_map.json"))

    # ----------------- FINAL: CODEWORD-ONLY CLASSIFICATION EVAL -----------------
    eval_result = {}
    def eval_rogue(split_name, y_true_local, yhat, yhat_rog_local, is_outliers=None):
        """
        Evaluate code-word predictions for a given test split of true rogues.
        """
        if is_outliers is not None:
            mask_outlier = is_outliers
            err_osr_outlier = float(is_outliers.mean()) if is_outliers.size else float("nan")
            yhat_rog_local[mask_outlier] = -1
            yhat[mask_outlier] = -1
        else:
            mask_outlier = np.zeros_like(y_true_local, dtype=bool)
            err_osr_outlier = 0.0

        if len(cluster_to_rogue_map) == 0:
            # no mapped clusters -> everything unmapped
            for i in range(len(yhat_rog_local)):
                yhat_rog_local[i] = -1

            acc = 0.0
            is_correct = np.zeros_like(y_true_local, dtype=bool)
            is_known = (yhat >= 0) & (yhat < num_classes) & ~mask_outlier
            is_other_rogue = np.zeros_like(y_true_local, dtype=bool)
            is_unmapped = (~is_known) & ~mask_outlier
            
            err_known = float(is_known.mean()) if is_known.size else float("nan")
            err_other = 0.0
            err_unmapped = float(is_unmapped.mean()) if is_unmapped.size else float("nan")
            
            frac_pred_known = float(np.mean((yhat >= 0) & (yhat < num_classes))) if yhat.size else float("nan")
            frac_pred_cluster = float(np.mean(yhat >= num_classes)) if yhat.size else float("nan")
            frac_mapped = 0.0

            print(f"[CW-{split_name}] acc_mapped=0.000 (No mapped clusters) err_osr_outlier={err_osr_outlier:.3%}")
            return {
                "acc_mapped": acc,
                "err_known": err_known,
                "err_other_rogue": err_other,
                "err_unmapped_cluster": err_unmapped,
                "err_post_aug_outlier": err_osr_outlier,
                "pred_known_fraction": frac_pred_known,
                "pred_cluster_fraction": frac_pred_cluster,
                "mapped_cluster_fraction": frac_mapped,
                "n": int(y_true_local.shape[0]),
                "breakdown": _rogue_breakdown(
                    y_true_local=y_true_local, yhat=yhat,
                    yhat_rog_local=yhat_rog_local,
                    is_outlier=mask_outlier, num_classes=num_classes),
            }
        else:
            for i in range(len(yhat)):
                c_lbl = int(yhat[i])
                if c_lbl in cluster_to_rogue_map:
                    yhat_rog_local[i] = cluster_to_rogue_map[c_lbl]
                else:
                    yhat_rog_local[i] = -1

            acc = float(np.mean((yhat_rog_local == y_true_local) & ~mask_outlier)) if y_true_local.size else float("nan")
            
            # error breakdown
            is_correct = (yhat_rog_local == y_true_local) & ~mask_outlier
            is_known = (yhat >= 0) & (yhat < num_classes) & ~mask_outlier
            is_other_rogue = (~is_correct) & (~is_known) & (yhat_rog_local != -1) & ~mask_outlier
            is_unmapped = (~is_known) & (yhat_rog_local == -1) & ~mask_outlier
            
            err_known = float(is_known.mean()) if is_known.size else float("nan")
            err_other = float(is_other_rogue.mean()) if is_other_rogue.size else float("nan")
            err_unmapped = float(is_unmapped.mean()) if is_unmapped.size else float("nan")
            
            frac_pred_known = float(np.mean((yhat >= 0) & (yhat < num_classes))) if yhat.size else float("nan")
            frac_pred_cluster = float(np.mean(yhat >= num_classes)) if yhat.size else float("nan")
            frac_mapped = float(np.mean((yhat_rog_local != -1) & ~mask_outlier)) if yhat.size else float("nan")

            print(f"[CW-{split_name}] acc_mapped={acc:.3%}  err_known={err_known:.3%}  err_other_rogue={err_other:.3%}  err_unmap={err_unmapped:.3%}  err_outlier={err_osr_outlier:.3%}")
            return {
                "acc_mapped": acc,
                "err_known": err_known,
                "err_other_rogue": err_other,
                "err_unmapped_cluster": err_unmapped,
                "err_post_aug_outlier": err_osr_outlier,
                "pred_known_fraction": frac_pred_known,
                "pred_cluster_fraction": frac_pred_cluster,
                "mapped_cluster_fraction": frac_mapped,
                "n": int(y_true_local.shape[0]),
                "breakdown": _rogue_breakdown(
                    y_true_local=y_true_local, yhat=yhat,
                    yhat_rog_local=yhat_rog_local,
                    is_outlier=mask_outlier, num_classes=num_classes),
            }

    if bool(cfg.get("enable_codeword_test", True)):
        print("\n========== CODEWORD-ONLY CLASSIFICATION (AFTER AUGMENTATION) ==========")
        codebook_final = model.quantizer.codebook.weight.detach().cpu().float().numpy()

        yhat_enroll, D_enroll, _ = predict_by_codewords(Z_enroll_osr, codebook_final, codeword_labels)
        is_outlier_enroll = _check_outliers_post_aug(Z_enroll_osr, codebook_final, cfg, tune_res_post_aug, db_post_aug, thr_post_aug)
        
        yhat_rog_disc, _, _ = predict_by_codewords(Z_rog_disc, codebook_final, codeword_labels)
        is_outlier_disc = _check_outliers_post_aug(Z_rog_disc, codebook_final, cfg, tune_res_post_aug, db_post_aug, thr_post_aug)
        
        yhat_rog_test, _, _  = predict_by_codewords(Z_rog_test, codebook_final, codeword_labels)
        is_outlier_test = _check_outliers_post_aug(Z_rog_test, codebook_final, cfg, tune_res_post_aug, db_post_aug, thr_post_aug)

        # ENROLL eval
        acc_enroll = float(np.mean((yhat_enroll == y_enroll_osr) & ~is_outlier_enroll)) if y_enroll_osr.size else float("nan")
        err_outlier_enroll = float(is_outlier_enroll.mean()) if is_outlier_enroll.size else 0.0
        print(f"[CW-ENROLL] close-set acc={acc_enroll:.3%} err_outlier={err_outlier_enroll:.3%}")
        eval_result["enroll_osr"] = {"close_set_acc_post_aug": acc_enroll, "err_post_aug_outlier": err_outlier_enroll}

        # --- Where did the closed-set accuracy go? (exact partition, counts) ---
        # Every ENROLL_OSR sample falls in exactly one bucket:
        #   correct        -> predicted its own enrolled device
        #   other_legit    -> predicted a DIFFERENT enrolled device      (label < num_classes)
        #   new_class      -> predicted a discovered rogue codeword      (label >= num_classes)
        #   osr_outlier    -> rejected by the post-augmentation OSR check
        # Emitted as counts so the drop is attributable, not just its magnitude.
        eval_result["enroll_osr"]["breakdown"] = _cs_breakdown(
            y_true=y_enroll_osr, yhat=yhat_enroll,
            is_outlier=is_outlier_enroll, num_classes=num_classes,
        )

        # ROGUE_DISC
        yhat_rog_local_disc = np.full_like(y_rog_disc, fill_value=-1, dtype=np.int64)
        res_disc = eval_rogue("ROGUE_DISC", y_rog_disc, yhat_rog_disc, yhat_rog_local_disc, is_outliers=is_outlier_disc)
        eval_result["rogue_disc"] = res_disc

        # ROGUE_TEST
        yhat_rog_local_test = np.full_like(y_rog_test, fill_value=-1, dtype=np.int64)
        res_test = eval_rogue("ROGUE_TEST", y_rog_test, yhat_rog_test, yhat_rog_local_test, is_outliers=is_outlier_test)
        eval_result["rogue_test"] = res_test
        
        closeset_acc_post = acc_enroll
        frac_pred_cluster_post = float(np.mean(yhat_enroll >= num_classes)) if yhat_enroll.size else float("nan")

        # Finish populating eval_result from the previous block
        eval_result["label_space"] = {
            "known_labels": f"[0..{num_classes-1}] (enroll local)",
            "cluster_labels": f"[{num_classes}..] (num_classes + cluster_id)",
        }

        with open(os.path.join(out_dir, "eval_codeword_only.json"), "w", encoding="utf-8") as f:
            json.dump(eval_result, f, indent=2)
        print("[SAVED] eval_codeword_only.json:", os.path.join(out_dir, "eval_codeword_only.json"))

    # ----------------- Save metrics summary -----------------
    metrics = {
        "config": cfg,
    
        # ---------------- data / splits ----------------
        "tx_splits": {
            "trained": tx_train_list,
            "enroll": tx_enroll_list,
            "rogue": tx_rog_list,
        },
        "enroll_split": {
            "init_frac": float(cfg["enroll_init_frac"]),
            "n_total": int(n_enroll),
            "n_init": int(init_idx.size),
            "n_osr": int(osr_idx.size),
        },
        "rogue_split": {
            "discovery_frac": float(cfg["rogue_discovery_frac"]),
            "n_total": int(n_rog),
            "n_disc": int(sig_rog_disc.shape[0]),
            "n_test": int(sig_rog_test.shape[0]),
        },
    
        # ---------------- OSR ----------------
        "osr_pool": {
            "pool_mode": pool_mode,
            "contents": "ENROLL_OSR + ROGUE_DISC",
            "n_legit": int((y_true_pool == 0).sum()),
            "n_rogue": int((y_true_pool == 1).sum()),
        },
        "osr": {
            "method": method,
            "scores_file": f"scores_{method}_pool.npy",
            "threshold_used": float(thr_used) if thr_used is not None else None,
            "meta": osr_meta,
            "confusion": cm,
        },
        "dbscan_meta": dbscan_meta,   # None if not dbscan
    
        # ---------------- NCD ----------------
        "ncd": ncd_result,  # None if enable_ncd=False or nothing clustered
        "cluster_to_rogue_map": cluster_to_rogue_map,
    
        # ---------------- Codeword-only evaluation ----------------
        "codeword_eval": {
            "enroll_osr": eval_result.get("enroll_osr", {}),
            "rogue_disc": eval_result.get("rogue_disc", {}),
            "rogue_test": eval_result.get("rogue_test", {}),
            "label_space": {
                "known_labels": f"[0..{num_classes-1}] (enroll local)",
                "cluster_labels": f"[{num_classes}..] (num_classes + cluster_id)",
            },
        },
    
        # ---------------- notes ----------------
        "notes": [
            "ROGUE_TEST is held out from OSR/NCD/augmentation; only evaluated by codeword-only classification at the end.",
            "After augmentation there is no classifier training and no classifier inference; classification is nearest-codeword label only.",
            "Original codeword labels are assigned once using classifier(codeword). New codewords get labels from DBSCAN clusters (offset by num_classes).",
        ],
    }


    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"[CLOSESET | ENROLL_OSR] pre={closeset_acc_pre:.3%}")

    # If augmented artifacts exist but not saved (e.g., no clusters), save current ones anyway
    np.save(os.path.join(out_dir, "codebook_final.npy"), model.quantizer.codebook.weight.detach().cpu().float().numpy())
    np.save(os.path.join(out_dir, "codeword_labels_final.npy"), codeword_labels)

    print("\n[SAVED] Results directory:", out_dir)


if __name__ == "__main__":
    main()
