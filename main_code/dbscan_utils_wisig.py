#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

from sklearn.cluster import DBSCAN
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import hdbscan as _hdbscan_lib


@dataclass
class DBSCANTuneResult:
    best_params: Dict
    tried: List[Dict]
    scaler: Optional[StandardScaler]
    X_tr: np.ndarray
    X_val: np.ndarray


def _kdist_quantiles(X_tr: np.ndarray, k: int,
                     quantiles=(0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.99)) -> np.ndarray:
    """k-distance quantiles used as eps candidates."""
    k = max(2, int(k))
    nn = NearestNeighbors(n_neighbors=k, metric="euclidean")
    nn.fit(X_tr)
    dists, _ = nn.kneighbors(X_tr)
    kdist = dists[:, -1]
    return np.unique(np.quantile(kdist, quantiles))


def min_dist_to_cores(db: DBSCAN, X: np.ndarray) -> np.ndarray:
    """Return min distance to DBSCAN core points for each X (inf if no cores)."""
    core_X = db.components_
    if core_X is None or core_X.shape[0] == 0:
        return np.full((X.shape[0],), np.inf, dtype=float)

    nn = NearestNeighbors(n_neighbors=1, metric="euclidean")
    nn.fit(core_X)
    dists, _ = nn.kneighbors(X)
    return dists[:, 0]


def reject_rate_known_val(db: DBSCAN, X_val: np.ndarray) -> float:
    """Known-only false unknown rate (unknown if minDistToCore > eps)."""
    scores = min_dist_to_cores(db, X_val)
    pred_unknown = (scores > float(db.eps)).astype(np.int32)
    return float(np.mean(pred_unknown))


def coverage_and_silhouette_train(db: DBSCAN, X_tr: np.ndarray) -> Tuple[float, float]:
    """Coverage + silhouette on training (excluding noise)."""
    labels = db.labels_
    non_noise = (labels != -1)
    coverage = float(np.mean(non_noise))

    sil = float("nan")
    if np.sum(non_noise) > 10:
        uniq = np.unique(labels[non_noise])
        if len(uniq) >= 2:
            sil = float(silhouette_score(X_tr[non_noise], labels[non_noise]))
    return coverage, sil


def tune_dbscan_known_only(
    X_known: np.ndarray,
    standardize: bool = False,
    val_frac: float = 0.2,
    seed: int = 0,
    min_samples_grid=(5, 8, 10, 12, 15, 20, 30),
    eps_quantiles=(0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.99),
    target_reject: float = 0.01,   # <= 1% known rejected on validation
    min_coverage: float = 0.60,    # >= 60% of known_train covered
    alpha: float = 2.0,
    beta: float = 0.5,
    relax_if_fail: bool = True,
) -> DBSCANTuneResult:
    """
    Tune DBSCAN using ONLY known data (no rogue).
    Hard constraints:
      - reject_known_val <= target_reject
      - coverage_train   >= min_coverage
    Objective:
      objective = silhouette - alpha*reject - beta*(1-coverage)

    If no config meets constraints and relax_if_fail=True:
      - rerun WITHOUT constraints and pick best objective.
    """
    X = X_known.astype(np.float32, copy=False)

    scaler = None
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    X_tr, X_val = train_test_split(X, test_size=val_frac, random_state=seed, shuffle=True)

    tried = []
    best = None
    best_obj = -1e18

    def eval_one(eps: float, ms: int, enforce_constraints: bool):
        nonlocal best, best_obj

        db = DBSCAN(eps=float(eps), min_samples=int(ms), metric="euclidean")
        db.fit(X_tr)

        reject_val = reject_rate_known_val(db, X_val)
        coverage_tr, sil_tr = coverage_and_silhouette_train(db, X_tr)

        # constraints
        if enforce_constraints:
            if coverage_tr < min_coverage:
                return
            if reject_val > target_reject:
                return

        sil_eff = sil_tr if not np.isnan(sil_tr) else -1.0
        obj = sil_eff - alpha * reject_val - beta * (1.0 - coverage_tr)

        row = {
            "eps": float(eps),
            "min_samples": int(ms),
            "reject_known_val": float(reject_val),
            "coverage_train": float(coverage_tr),
            "silhouette_train": float(sil_tr) if not np.isnan(sil_tr) else np.nan,
            "objective": float(obj),
            "constraints_enforced": bool(enforce_constraints),
        }
        tried.append(row)

        if obj > best_obj:
            best_obj = obj
            best = row

    # Pass 1: enforce constraints
    for ms in min_samples_grid:
        eps_candidates = _kdist_quantiles(X_tr, k=ms, quantiles=eps_quantiles)
        for eps in eps_candidates:
            eval_one(eps=float(eps), ms=int(ms), enforce_constraints=True)

    # If failed, relax
    if best is None and relax_if_fail:
        for ms in min_samples_grid:
            eps_candidates = _kdist_quantiles(X_tr, k=ms, quantiles=eps_quantiles)
            for eps in eps_candidates:
                eval_one(eps=float(eps), ms=int(ms), enforce_constraints=False)

    if best is None:
        raise RuntimeError("DBSCAN tuning failed: no candidates evaluated (check X_known size).")

    best_params = {
        "eps": float(best["eps"]),
        "min_samples": int(best["min_samples"]),
        "standardize": bool(standardize),
    }

    return DBSCANTuneResult(
        best_params=best_params,
        tried=tried,
        scaler=scaler,
        X_tr=X_tr,
        X_val=X_val,
    )


def fit_dbscan_on_known(X_known: np.ndarray, best_params: Dict, scaler: Optional[StandardScaler] = None) -> DBSCAN:
    """Fit DBSCAN on known data in the SAME feature space used at test time."""
    X = X_known.astype(np.float32, copy=False)
    if scaler is not None:
        X = scaler.transform(X)
    db = DBSCAN(
        eps=float(best_params["eps"]),
        min_samples=int(best_params["min_samples"]),
        metric="euclidean",
    )
    db.fit(X)
    return db


# ==================== HDBSCAN utilities ====================

@dataclass
class HDBSCANTuneResult:
    best_params: Dict
    tried: List[Dict]
    scaler: Optional[StandardScaler]
    X_tr: np.ndarray
    X_val: np.ndarray


def _hdbscan_reject_rate_val(clusterer, X_val: np.ndarray) -> float:
    """
    Reject rate on validation data.
    Uses approximate_predict to assign val points to clusters found on train.
    Points assigned label -1 (noise) are considered 'rejected'.
    """
    labels_val, _ = _hdbscan_lib.approximate_predict(clusterer, X_val)
    return float(np.mean(labels_val == -1))


def _hdbscan_coverage_and_silhouette(clusterer, X_tr: np.ndarray) -> Tuple[float, float]:
    """Coverage + silhouette on training data (excluding noise)."""
    labels = clusterer.labels_
    non_noise = (labels != -1)
    coverage = float(np.mean(non_noise))

    sil = float("nan")
    if np.sum(non_noise) > 10:
        uniq = np.unique(labels[non_noise])
        if len(uniq) >= 2:
            sil = float(silhouette_score(X_tr[non_noise], labels[non_noise]))
    return coverage, sil


def tune_hdbscan_known_only(
    X_known: np.ndarray,
    standardize: bool = False,
    val_frac: float = 0.2,
    seed: int = 0,
    min_cluster_size_grid=(10, 15, 20, 30, 50),
    min_samples_grid=(3, 5, 8, 10, 15),
    target_reject: float = 0.03,
    min_coverage: float = 0.60,
    alpha: float = 2.0,
    beta: float = 0.5,
    relax_if_fail: bool = True,
) -> HDBSCANTuneResult:
    """
    Tune HDBSCAN using ONLY known data (no rogue).
    Grid-searches (min_cluster_size, min_samples).
    Hard constraints:
      - reject_known_val <= target_reject
      - coverage_train   >= min_coverage
    Objective:
      objective = silhouette - alpha*reject - beta*(1-coverage)

    If no config meets constraints and relax_if_fail=True:
      - rerun WITHOUT constraints and pick best objective.
    """
    X = X_known.astype(np.float32, copy=False)

    scaler = None
    if standardize:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    X_tr, X_val = train_test_split(X, test_size=val_frac, random_state=seed, shuffle=True)

    tried = []
    best = None
    best_obj = -1e18

    def eval_one(mcs: int, ms: int, enforce_constraints: bool):
        nonlocal best, best_obj

        # min_samples must be <= min_cluster_size for hdbscan
        ms_eff = min(int(ms), int(mcs))

        clusterer = _hdbscan_lib.HDBSCAN(
            min_cluster_size=int(mcs),
            min_samples=int(ms_eff),
            metric="euclidean",
            prediction_data=True,
        )
        clusterer.fit(X_tr)

        reject_val = _hdbscan_reject_rate_val(clusterer, X_val)
        coverage_tr, sil_tr = _hdbscan_coverage_and_silhouette(clusterer, X_tr)

        if enforce_constraints:
            if coverage_tr < min_coverage:
                return
            if reject_val > target_reject:
                return

        sil_eff = sil_tr if not np.isnan(sil_tr) else -1.0
        obj = sil_eff - alpha * reject_val - beta * (1.0 - coverage_tr)

        row = {
            "min_cluster_size": int(mcs),
            "min_samples": int(ms_eff),
            "reject_known_val": float(reject_val),
            "coverage_train": float(coverage_tr),
            "silhouette_train": float(sil_tr) if not np.isnan(sil_tr) else np.nan,
            "objective": float(obj),
            "constraints_enforced": bool(enforce_constraints),
        }
        tried.append(row)

        if obj > best_obj:
            best_obj = obj
            best = row

    # Pass 1: enforce constraints
    for mcs in min_cluster_size_grid:
        for ms in min_samples_grid:
            eval_one(mcs=int(mcs), ms=int(ms), enforce_constraints=True)

    # If failed, relax
    if best is None and relax_if_fail:
        for mcs in min_cluster_size_grid:
            for ms in min_samples_grid:
                eval_one(mcs=int(mcs), ms=int(ms), enforce_constraints=False)

    if best is None:
        raise RuntimeError("HDBSCAN tuning failed: no candidates evaluated (check X_known size).")

    best_params = {
        "min_cluster_size": int(best["min_cluster_size"]),
        "min_samples": int(best["min_samples"]),
        "standardize": bool(standardize),
    }

    return HDBSCANTuneResult(
        best_params=best_params,
        tried=tried,
        scaler=scaler,
        X_tr=X_tr,
        X_val=X_val,
    )


def fit_hdbscan_on_known(X_known: np.ndarray, best_params: Dict, scaler: Optional[StandardScaler] = None):
    """Fit HDBSCAN on known data in the SAME feature space used at test time."""
    X = X_known.astype(np.float32, copy=False)
    if scaler is not None:
        X = scaler.transform(X)
    clusterer = _hdbscan_lib.HDBSCAN(
        min_cluster_size=int(best_params["min_cluster_size"]),
        min_samples=int(best_params["min_samples"]),
        metric="euclidean",
        prediction_data=True,
    )
    clusterer.fit(X)
    return clusterer
