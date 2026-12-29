#!/usr/bin/env python3
"""Offline pre-execution failure prediction & Option 3 vs Option 2 diagnostic.

Evaluates the features extracted by ``vla_pre_exec_extract.py`` (``features_physical.csv``
and ``features_latents.npz``) to answer three research questions before choosing
between **Option 3 (Flow-Guidance / Trajectory Reranking)** and **Option 2
(Latent Connector / Soft-Prompt Fusion)**:

  1. **Binary pre-execution failure prediction** (AUROC, AUPRC, TPR@5%FPR,
     TPR@10%FPR, Balanced Accuracy) via 5-fold stratified CV:
       - Block P only (physical / multi-seed action-chunk features)
       - Block L only (SAFE-style unsupervised OOD distance to ``Success=TRUE``
         manifold via cosine kNN & PCA-Mahalanobis, plus supervised L2-logistic
         probes on PaliGemma VLM and Action-Expert hidden states)
       - Block P + L combined (late-fusion logit blend + early-fusion model)
       - Single-feature AUROC leaderboard

  2. **Failure-mode separation** (macro-F1 + confusion matrix) across:
       - ``success``
       - ``zero_movement``
       - ``oscillation``
       - ``wrong_target`` / ``other_moving_fail`` (merges optional ``--extra-labels``
         CSV with ``episode_id,failure_mode`` if you have tagged the 49 moving
         non-oscillating failures)

  3. **Option 3 vs Option 2 Support Test (Best-of-K Seed Diversity)**:
       - Quantifies whether failed episodes still contain valid / escaping seeds
         within the K denoised trajectories (e.g., multimodal EE clusters on
         ``wrong_target``, moving seeds on ``zero_movement``, calm seeds on
         ``oscillation``), and exports a triage CSV (``best_of_k_triage.csv``)
         of failed episodes ranked by seed multimodality.

Runs on CPU anywhere (laptop or workstation). Requires ``numpy`` and ``scikit-learn``.

Usage::

    python vla_pre_exec_eval.py \\
        --in-dir pre_exec_diagnostic \\
        --chunk-idx 0 \\
        --out-dir pre_exec_diagnostic/eval_report
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

META_COLS = {
    "episode_id",
    "chunk_idx",
    "timestep",
    "object_type",
    "task",
    "Success",
    "manual_label",
    "oscillation_class",
    "rule_flag",
    "existing_label",
}

LATENT_KEYS = [
    "vlm_full_mean",
    "vlm_img_mean",
    "vlm_lang_mean",
    "vlm_lang_last",
    "expert_t1_mean",
    "expert_t0_mean",
]


# --------------------------------------------------------------------------- #
# Data loading & label derivation
# --------------------------------------------------------------------------- #

def load_dataset(in_dir: Path, chunk_idx: int, extra_labels_path: Path | None):
    csv_path = in_dir / "features_physical.csv"
    npz_path = in_dir / "features_latents.npz"

    with csv_path.open("r", newline="") as f:
        all_rows = list(csv.DictReader(f))

    keep_indices = [
        i for i, r in enumerate(all_rows)
        if int(r.get("chunk_idx", 0)) == chunk_idx
        and r.get("Success", "").upper() in ("TRUE", "FALSE")
    ]
    rows = [all_rows[i] for i in keep_indices]
    if not rows:
        raise ValueError(f"No labeled rows found for chunk_idx={chunk_idx} in {csv_path}")

    extra_map: dict[str, str] = {}
    if extra_labels_path is not None:
        with extra_labels_path.open("r", newline="") as f:
            for r in csv.DictReader(f):
                eid = (r.get("episode_id") or "").strip()
                fm = (r.get("failure_mode") or "").strip().lower()
                if eid and fm:
                    extra_map[eid] = fm

    phys_cols = [c for c in rows[0].keys() if c not in META_COLS]
    x_phys = np.zeros((len(rows), len(phys_cols)), dtype=np.float64)
    for i, r in enumerate(rows):
        for j, c in enumerate(phys_cols):
            val = r.get(c, "")
            try:
                x_phys[i, j] = float(val) if val not in ("", "nan", "NaN", "None") else np.nan
            except ValueError:
                x_phys[i, j] = np.nan

    # Drop all-NaN physical columns (e.g. EE columns if FK was unavailable)
    valid_cols = ~np.all(np.isnan(x_phys), axis=0)
    phys_cols = [c for c, ok in zip(phys_cols, valid_cols) if ok]
    x_phys = x_phys[:, valid_cols]

    # Binary label: 1 = Failure (Success=FALSE), 0 = Success (Success=TRUE)
    y_fail = np.array([1 if r["Success"].upper() == "FALSE" else 0 for r in rows], dtype=int)

    # Multi-class failure mode label
    modes = []
    for r in rows:
        eid = r["episode_id"]
        if r["Success"].upper() == "TRUE":
            modes.append("success")
        elif eid in extra_map:
            modes.append(extra_map[eid])
        elif r.get("manual_label", "").lower() == "oscillation":
            modes.append("oscillation")
        elif r.get("oscillation_class", "").lower() == "zero_movement":
            modes.append("zero_movement")
        else:
            modes.append("other_moving_fail")
    y_mode = np.array(modes)

    npz = np.load(npz_path, allow_pickle=False)
    latents = {}
    for k in LATENT_KEYS:
        if k in npz.files:
            latents[k] = npz[k][keep_indices].astype(np.float64)
    actions_real = npz["actions_real"][keep_indices] if "actions_real" in npz.files else None
    ee_traj = npz["ee_trajectories"][keep_indices] if "ee_trajectories" in npz.files else None

    return rows, phys_cols, x_phys, y_fail, y_mode, latents, actions_real, ee_traj


# --------------------------------------------------------------------------- #
# Metrics & SAFE-style OOD scorers
# --------------------------------------------------------------------------- #

def binary_metrics(y_true: np.ndarray, scores: np.ndarray) -> dict:
    """Compute AUROC, AUPRC, TPR@5%FPR, TPR@10%FPR, and best Balanced Accuracy."""
    finite = np.isfinite(scores)
    y_t = y_true[finite]
    s = scores[finite]
    if len(np.unique(y_t)) < 2:
        return {"auroc": float("nan"), "auprc": float("nan"),
                "tpr_at_5fpr": float("nan"), "tpr_at_10fpr": float("nan"),
                "bal_acc": float("nan")}

    auroc = float(roc_auc_score(y_t, s))
    auprc = float(average_precision_score(y_t, s))
    fpr, tpr, thresholds = roc_curve(y_t, s)

    def _tpr_at(target_fpr: float) -> float:
        idx = np.where(fpr <= target_fpr)[0]
        return float(tpr[idx[-1]]) if len(idx) else 0.0

    # Balanced accuracy at Youden-optimal threshold (diagnostic upper bound)
    youden = tpr - fpr
    best_thr = thresholds[int(np.argmax(youden))]
    bal_acc = float(balanced_accuracy_score(y_t, (s >= best_thr).astype(int)))

    return {
        "auroc": auroc,
        "auprc": auprc,
        "tpr_at_5fpr": _tpr_at(0.05),
        "tpr_at_10fpr": _tpr_at(0.10),
        "bal_acc": bal_acc,
    }


def _safe_cosine_knn_scores(x_train_ok: np.ndarray, x_eval: np.ndarray, k: int = 5) -> np.ndarray:
    """Mean cosine distance to the k nearest in-distribution (Success=TRUE) neighbors."""
    k_eff = min(k, len(x_train_ok))
    tr_norm = x_train_ok / np.clip(np.linalg.norm(x_train_ok, axis=1, keepdims=True), 1e-8, None)
    ev_norm = x_eval / np.clip(np.linalg.norm(x_eval, axis=1, keepdims=True), 1e-8, None)
    sims = ev_norm @ tr_norm.T  # (N_eval, N_tr_ok)
    # Largest k similarities -> smallest k cosine distances
    topk = np.partition(sims, -k_eff, axis=1)[:, -k_eff:]
    return 1.0 - topk.mean(axis=1)


def _safe_mahalanobis_scores(
    x_train_ok: np.ndarray, x_eval: np.ndarray, max_components: int = 32, reg: float = 1e-2
) -> np.ndarray:
    """PCA-whitened Mahalanobis distance to the Success=TRUE manifold (SAFE-style)."""
    n_comp = min(max_components, x_train_ok.shape[0] - 1, x_train_ok.shape[1])
    if n_comp < 2:
        return np.zeros(len(x_eval), dtype=np.float64)
    scaler = StandardScaler()
    tr_s = scaler.fit_transform(x_train_ok)
    ev_s = scaler.transform(x_eval)
    pca = PCA(n_components=n_comp, random_state=42)
    tr_p = pca.fit_transform(tr_s)
    ev_p = pca.transform(ev_s)
    mu = tr_p.mean(axis=0)
    var = tr_p.var(axis=0) + reg
    diff = ev_p - mu[None, :]
    return np.sqrt(np.sum((diff ** 2) / var[None, :], axis=1))


# --------------------------------------------------------------------------- #
# Cross-validated evaluation suites
# --------------------------------------------------------------------------- #

def eval_binary_cv(
    x_phys: np.ndarray,
    phys_cols: list[str],
    latents: dict[str, np.ndarray],
    y_fail: np.ndarray,
    n_splits: int = 5,
    knn_k: int = 5,
) -> tuple[dict[str, dict], dict[str, np.ndarray], list[tuple[str, float]]]:
    """Run 5-fold stratified CV for Block P, Block L (SAFE OOD + supervised), and P+L."""
    min_class = int(min((y_fail == 0).sum(), (y_fail == 1).sum()))
    n_splits = max(2, min(n_splits, min_class))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    n = len(y_fail)

    oof_scores: dict[str, np.ndarray] = {}

    def _init_oof(name: str):
        oof_scores[name] = np.full(n, np.nan, dtype=np.float64)

    # 1. Block P: Logistic Regression
    _init_oof("P_logreg")
    for tr, va in skf.split(x_phys, y_fail):
        pipe = Pipeline([
            ("imp", SimpleImputer(strategy="median")),
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")),
        ])
        pipe.fit(x_phys[tr], y_fail[tr])
        oof_scores["P_logreg"][va] = pipe.predict_proba(x_phys[va])[:, 1]

    # 2. Block L: per latent representation (SAFE kNN, SAFE Mahalanobis, Supervised LogReg)
    best_l_sup_name = None
    best_l_sup_auc = -1.0
    best_l_ood_name = None
    best_l_ood_auc = -1.0

    for k_name, x_lat in latents.items():
        name_knn = f"L_{k_name}_safe_knn"
        name_mah = f"L_{k_name}_safe_maha"
        name_sup = f"L_{k_name}_logreg"
        for nm in (name_knn, name_mah, name_sup):
            _init_oof(nm)

        for tr, va in skf.split(x_lat, y_fail):
            ok_tr = x_lat[tr][y_fail[tr] == 0]
            if len(ok_tr) >= 3:
                oof_scores[name_knn][va] = _safe_cosine_knn_scores(ok_tr, x_lat[va], k=knn_k)
                oof_scores[name_mah][va] = _safe_mahalanobis_scores(ok_tr, x_lat[va])

            n_pca = min(32, len(tr) - 2, x_lat.shape[1])
            pipe = Pipeline([
                ("sc", StandardScaler()),
                ("pca", PCA(n_components=max(2, n_pca), random_state=42)),
                ("clf", LogisticRegression(C=0.3, max_iter=1000, class_weight="balanced")),
            ])
            pipe.fit(x_lat[tr], y_fail[tr])
            oof_scores[name_sup][va] = pipe.predict_proba(x_lat[va])[:, 1]

        sup_auc = binary_metrics(y_fail, oof_scores[name_sup])["auroc"]
        if np.isfinite(sup_auc) and sup_auc > best_l_sup_auc:
            best_l_sup_auc = sup_auc
            best_l_sup_name = name_sup

        for nm in (name_knn, name_mah):
            ood_auc = binary_metrics(y_fail, oof_scores[nm])["auroc"]
            if np.isfinite(ood_auc) and ood_auc > best_l_ood_auc:
                best_l_ood_auc = ood_auc
                best_l_ood_name = nm

    # 3. Block P + L Combined (late fusion & early fusion with best latent)
    if best_l_sup_name is not None:
        # Late fusion: z-scored average of P_logreg + best L_logreg
        p_s = oof_scores["P_logreg"]
        l_s = oof_scores[best_l_sup_name]
        p_z = (p_s - np.nanmean(p_s)) / max(np.nanstd(p_s), 1e-8)
        l_z = (l_s - np.nanmean(l_s)) / max(np.nanstd(l_s), 1e-8)
        oof_scores[f"P+L_late ({best_l_sup_name})"] = 0.5 * p_z + 0.5 * l_z

        # Early fusion: P + PCA(best latent) + SAFE kNN distance
        best_lat_key = best_l_sup_name.removeprefix("L_").removesuffix("_logreg")
        x_lat_best = latents[best_lat_key]
        early_name = f"P+L_early ({best_lat_key})"
        _init_oof(early_name)
        for tr, va in skf.split(x_phys, y_fail):
            imp = SimpleImputer(strategy="median")
            sc_p = StandardScaler()
            xp_tr = sc_p.fit_transform(imp.fit_transform(x_phys[tr]))
            xp_va = sc_p.transform(imp.transform(x_phys[va]))

            sc_l = StandardScaler()
            n_pca = min(16, len(tr) - 2, x_lat_best.shape[1])
            pca = PCA(n_components=max(2, n_pca), random_state=42)
            xl_tr = pca.fit_transform(sc_l.fit_transform(x_lat_best[tr]))
            xl_va = pca.transform(sc_l.transform(x_lat_best[va]))

            ok_tr = x_lat_best[tr][y_fail[tr] == 0]
            ood_tr = _safe_cosine_knn_scores(ok_tr, x_lat_best[tr], k=knn_k)[:, None]
            ood_va = _safe_cosine_knn_scores(ok_tr, x_lat_best[va], k=knn_k)[:, None]
            sc_o = StandardScaler()
            ood_tr = sc_o.fit_transform(ood_tr)
            ood_va = sc_o.transform(ood_va)

            x_tr_all = np.hstack([xp_tr, xl_tr, ood_tr])
            x_va_all = np.hstack([xp_va, xl_va, ood_va])
            clf = LogisticRegression(C=0.3, max_iter=1000, class_weight="balanced")
            clf.fit(x_tr_all, y_fail[tr])
            oof_scores[early_name][va] = clf.predict_proba(x_va_all)[:, 1]

    if best_l_ood_name is not None:
        p_s = oof_scores["P_logreg"]
        o_s = oof_scores[best_l_ood_name]
        p_z = (p_s - np.nanmean(p_s)) / max(np.nanstd(p_s), 1e-8)
        o_z = (o_s - np.nanmean(o_s)) / max(np.nanstd(o_s), 1e-8)
        oof_scores[f"P+L_ood_late ({best_l_ood_name})"] = 0.5 * p_z + 0.5 * o_z

    summary = {name: binary_metrics(y_fail, sc) for name, sc in oof_scores.items()}

    # Single-feature AUROC leaderboard (symmetric: reports max(auc, 1-auc) and sign)
    leaderboard = []
    for j, col in enumerate(phys_cols):
        vals = x_phys[:, j]
        fin = np.isfinite(vals)
        if fin.sum() < 10 or len(np.unique(y_fail[fin])) < 2:
            continue
        auc = float(roc_auc_score(y_fail[fin], vals[fin]))
        direction = "+" if auc >= 0.5 else "-"
        leaderboard.append((f"{col} ({direction})", max(auc, 1.0 - auc)))
    leaderboard.sort(key=lambda x: x[1], reverse=True)

    return summary, oof_scores, leaderboard


def eval_multiclass_cv(
    x_phys: np.ndarray,
    latents: dict[str, np.ndarray],
    y_mode: np.ndarray,
    n_splits: int = 5,
) -> dict:
    """Multi-class failure-mode separation (macro-F1 + confusion matrix)."""
    counts = Counter(y_mode)
    valid_classes = sorted(c for c, cnt in counts.items() if cnt >= 2)
    mask = np.isin(y_mode, valid_classes)
    y_m = y_mode[mask]
    xp = x_phys[mask]
    min_cnt = min(Counter(y_m).values())
    n_sp = max(2, min(n_splits, min_cnt))
    skf = StratifiedKFold(n_splits=n_sp, shuffle=True, random_state=42)

    results = {}

    def _run_cv(name: str, feat_fn):
        preds = np.empty_like(y_m)
        for tr, va in skf.split(xp, y_m):
            xtr, xva = feat_fn(tr, va)
            clf = LogisticRegression(C=0.5, max_iter=1000, class_weight="balanced")
            clf.fit(xtr, y_m[tr])
            preds[va] = clf.predict(xva)
        macro_f1 = float(f1_score(y_m, preds, labels=valid_classes, average="macro", zero_division=0))
        per_class = f1_score(y_m, preds, labels=valid_classes, average=None, zero_division=0)
        cm = confusion_matrix(y_m, preds, labels=valid_classes)
        results[name] = {
            "macro_f1": macro_f1,
            "per_class_f1": {c: float(f) for c, f in zip(valid_classes, per_class)},
            "confusion_matrix": cm.tolist(),
            "classes": valid_classes,
        }

    def _p_only(tr, va):
        pipe = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
        return pipe.fit_transform(xp[tr]), pipe.transform(xp[va])

    _run_cv("P_only", _p_only)

    # Pick the primary latent (prefer expert_t0_mean, then vlm_full_mean)
    pref_order = ["expert_t0_mean", "vlm_full_mean", "vlm_lang_mean", "expert_t1_mean"]
    lat_key = next((k for k in pref_order if k in latents), next(iter(latents), None))
    if lat_key is not None:
        xl = latents[lat_key][mask]

        def _l_only(tr, va):
            n_pca = min(24, len(tr) - 2, xl.shape[1])
            pipe = Pipeline([("sc", StandardScaler()), ("pca", PCA(n_components=max(2, n_pca), random_state=42))])
            return pipe.fit_transform(xl[tr]), pipe.transform(xl[va])

        def _pl_both(tr, va):
            p_tr, p_va = _p_only(tr, va)
            l_tr, l_va = _l_only(tr, va)
            return np.hstack([p_tr, l_tr]), np.hstack([p_va, l_va])

        _run_cv(f"L_only ({lat_key})", _l_only)
        _run_cv(f"P+L ({lat_key})", _pl_both)

    return results


# --------------------------------------------------------------------------- #
# Option 3 vs Option 2 Decision Gate: Best-of-K Seed Support Analysis
# --------------------------------------------------------------------------- #

def analyze_best_of_k_support(
    rows: list[dict],
    y_mode: np.ndarray,
    actions_real: np.ndarray | None,
    ee_traj: np.ndarray | None,
    ee_gap_threshold_m: float = 0.05,
    no_move_threshold: float = 10.0,
) -> tuple[dict, list[dict]]:
    """Quantify whether failed episodes have escaping / multimodal seeds among K."""
    mode_stats: dict[str, dict] = {}
    triage_rows: list[dict] = []

    for mode in sorted(set(y_mode)):
        idxs = np.where(y_mode == mode)[0]
        n_m = len(idxs)
        escape_move = 0
        multimodal_ee = 0
        calm_seed = 0
        ee_gaps = []

        for idx in idxs:
            r = rows[idx]
            ee_gap = float(r.get("ee_end_cluster_gap", "nan") or "nan")
            ee_sil = float(r.get("ee_end_silhouette_2k", "nan") or "nan")
            no_move = float(r.get("no_move_frac", "nan") or "nan")
            peak_max = float(r.get("peak_disp_max", "nan") or "nan")
            frac_hv = float(r.get("chunk_frac_high_vel", "nan") or "nan")

            if np.isfinite(ee_gap):
                ee_gaps.append(ee_gap)
                if ee_gap >= ee_gap_threshold_m:
                    multimodal_ee += 1
            if np.isfinite(peak_max) and peak_max >= no_move_threshold:
                escape_move += 1
            if np.isfinite(frac_hv) and frac_hv < 1.0:
                calm_seed += 1

            if mode != "success":
                triage_rows.append({
                    "episode_id": r["episode_id"],
                    "object_type": r["object_type"],
                    "task": r["task"],
                    "mode": mode,
                    "ee_end_cluster_gap": round(ee_gap, 4) if np.isfinite(ee_gap) else "",
                    "ee_end_silhouette_2k": round(ee_sil, 3) if np.isfinite(ee_sil) else "",
                    "peak_disp_max": round(peak_max, 2) if np.isfinite(peak_max) else "",
                    "no_move_frac": round(no_move, 3) if np.isfinite(no_move) else "",
                    "chunk_frac_high_vel": round(frac_hv, 3) if np.isfinite(frac_hv) else "",
                })

        mode_stats[mode] = {
            "n": n_m,
            "frac_has_moving_seed": escape_move / max(n_m, 1),
            "frac_multimodal_ee": multimodal_ee / max(len(ee_gaps), 1) if ee_gaps else float("nan"),
            "median_ee_cluster_gap_m": float(np.median(ee_gaps)) if ee_gaps else float("nan"),
            "frac_has_calm_seed": calm_seed / max(n_m, 1),
        }

    triage_rows.sort(
        key=lambda d: float(d["ee_end_cluster_gap"]) if d["ee_end_cluster_gap"] != "" else -1.0,
        reverse=True,
    )
    return mode_stats, triage_rows


# --------------------------------------------------------------------------- #
# Markdown report generation
# --------------------------------------------------------------------------- #

def _fmt(v: float, prec: int = 3) -> str:
    return "N/A" if not np.isfinite(v) else f"{v:.{prec}f}"


def build_report(
    rows: list[dict],
    y_fail: np.ndarray,
    y_mode: np.ndarray,
    bin_summary: dict[str, dict],
    leaderboard: list[tuple[str, float]],
    mc_results: dict,
    bok_stats: dict,
) -> str:
    lines = [
        "# Pre-Execution Failure Prediction & Option 3 vs Option 2 Diagnostic",
        "",
        f"- **Episodes evaluated:** {len(rows)} "
        f"(`Success=TRUE`: {int((y_fail == 0).sum())}, `Success=FALSE`: {int((y_fail == 1).sum())})",
        f"- **Mode distribution:** {dict(sorted(Counter(y_mode).items()))}",
        "",
        "## 1. Binary Pre-Execution Failure Prediction (5-fold Stratified CV)",
        "",
        "| Model | AUROC | AUPRC | TPR@5%FPR | TPR@10%FPR | Bal Acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, m in sorted(bin_summary.items(), key=lambda kv: kv[1]["auroc"], reverse=True):
        lines.append(
            f"| {name} | {_fmt(m['auroc'])} | {_fmt(m['auprc'])} | "
            f"{_fmt(m['tpr_at_5fpr'])} | {_fmt(m['tpr_at_10fpr'])} | {_fmt(m['bal_acc'])} |"
        )

    lines += [
        "",
        "### Top 12 Single Physical Features (univariate AUROC)",
        "",
        "| Feature (direction) | AUROC |",
        "| --- | ---: |",
    ]
    for col, auc in leaderboard[:12]:
        lines.append(f"| `{col}` | {auc:.3f} |")

    lines += [
        "",
        "## 2. Multi-Class Failure-Mode Separation (5-fold Stratified CV)",
        "",
        "| Model | Macro-F1 | Per-class F1 |",
        "| --- | ---: | --- |",
    ]
    for name, res in mc_results.items():
        pc = ", ".join(f"`{k}`={v:.2f}" for k, v in res["per_class_f1"].items())
        lines.append(f"| {name} | {res['macro_f1']:.3f} | {pc} |")

    lines += [
        "",
        "## 3. Option 3 vs Option 2 Support Test (Best-of-K Seed Diversity)",
        "",
        "| Mode | N | Has Moving Seed | Multimodal EE (>=5 cm) | Median EE Gap (m) | Has Calm Seed |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mode, st in bok_stats.items():
        mm_val = st["frac_multimodal_ee"]
        mm_str = "N/A" if not np.isfinite(mm_val) else f"{100 * mm_val:.1f}%"
        lines.append(
            f"| `{mode}` | {st['n']} | {100*st['frac_has_moving_seed']:.1f}% | "
            f"{mm_str} | "
            f"{_fmt(st['median_ee_cluster_gap_m'], 4)} | {100*st['frac_has_calm_seed']:.1f}% |"
        )

    # Automated decision hint
    best_auc = max((m["auroc"] for m in bin_summary.values() if np.isfinite(m["auroc"])), default=0.0)
    moving_fail_key = "wrong_target" if "wrong_target" in bok_stats else "other_moving_fail"
    mm_frac = bok_stats.get(moving_fail_key, {}).get("frac_multimodal_ee", float("nan"))

    lines += [
        "",
        "## 4. Architectural Decision Summary",
        "",
        f"- **Best pre-execution failure AUROC:** `{best_auc:.3f}`",
        f"- **Multimodal EE seed spread on `{moving_fail_key}`:** "
        f"`{'N/A' if not np.isfinite(mm_frac) else f'{100*mm_frac:.1f}%'}`",
    ]
    if np.isfinite(mm_frac) and mm_frac >= 0.40 and best_auc >= 0.80:
        lines.append(
            "- **Signal:** Frozen PI0.5 shows substantial multi-seed support + strong "
            "pre-execution separability → **prototype Option 3 (Flow-Guidance / Reranking) first**."
        )
    else:
        lines.append(
            "- **Signal:** Failed modes appear unimodally collapsed or weakly separable "
            "in frozen PI0.5 → **prioritise Option 2 (Latent Connector / Soft-Prompt Fusion)** "
            "and use the P+L predictor as an auxiliary reward / curriculum signal."
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate pre-execution physical + SAFE latent features."
    )
    parser.add_argument("--in-dir", default="results/vla/pre_exec_diagnostic",
                        help="Directory containing features_physical.csv and features_latents.npz")
    parser.add_argument("--out-dir", default=None,
                        help="Output directory for report & triage CSV (default: <in-dir>/eval_report)")
    parser.add_argument("--chunk-idx", type=int, default=0,
                        help="Which extracted chunk_idx to evaluate (default: 0 = t=0)")
    parser.add_argument("--extra-labels", default=None,
                        help="Optional CSV with columns episode_id,failure_mode "
                             "(e.g., wrong_target vs grasp_fail)")
    parser.add_argument("--n-splits", type=int, default=5)
    parser.add_argument("--knn-k", type=int, default=5)
    parser.add_argument("--ee-gap-threshold", type=float, default=0.05,
                        help="EE cluster gap (metres) counting as multimodal (default: 0.05)")
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir) if args.out_dir else in_dir / "eval_report"
    out_dir.mkdir(parents=True, exist_ok=True)
    extra_path = Path(args.extra_labels) if args.extra_labels else None

    rows, phys_cols, x_phys, y_fail, y_mode, latents, actions_real, ee_traj = load_dataset(
        in_dir, args.chunk_idx, extra_path
    )

    bin_summary, _oof, leaderboard = eval_binary_cv(
        x_phys, phys_cols, latents, y_fail, n_splits=args.n_splits, knn_k=args.knn_k
    )
    mc_results = eval_multiclass_cv(x_phys, latents, y_mode, n_splits=args.n_splits)
    bok_stats, triage_rows = analyze_best_of_k_support(
        rows, y_mode, actions_real, ee_traj, ee_gap_threshold_m=args.ee_gap_threshold
    )

    report = build_report(rows, y_fail, y_mode, bin_summary, leaderboard, mc_results, bok_stats)
    print(report)

    (out_dir / "diagnostic_report.md").write_text(report)
    (out_dir / "diagnostic_metrics.json").write_text(
        json.dumps({
            "binary": bin_summary,
            "multiclass": mc_results,
            "best_of_k": bok_stats,
            "top_features": leaderboard[:20],
        }, indent=2) + "\n"
    )
    if triage_rows:
        triage_path = out_dir / "best_of_k_triage.csv"
        with triage_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(triage_rows[0].keys()))
            w.writeheader()
            w.writerows(triage_rows)
        print(f"Wrote {len(triage_rows)} failed episodes to {triage_path}")
    print(f"Wrote report to {out_dir / 'diagnostic_report.md'}")


if __name__ == "__main__":
    main()
