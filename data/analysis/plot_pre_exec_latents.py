#!/usr/bin/env python3
"""Visualise how stalls vs. moving episodes and moving failures separate in Pi0.5 latent space.

Reads ``pre_exec_diagnostic/features_physical.csv`` and
``pre_exec_diagnostic/features_latents.npz`` and produces a 4-panel figure:

  (A) vlm_lang_last PCA (PC1 vs PC3) — PC1 separates stalls from moving episodes
      (55.9% var), while orthogonal PC3 (5.4% var) separates moving failures from
      successes.
  (B) expert_t1_mean PCA (PC1 vs PC5) — pre-ODE Action Expert hidden state showing
      seen stalls (banana/pouch) and OOD stalls converging on the same PC1 axis
      (cos = +0.93).
  (C) vlm_lang_last PC1 histogram — showing the zero-stall region (PC1 < 0), the
      optimal stall threshold (+5.14), and chunk-0-pausing successes on the right.
  (D) ||vlm_lang_last||_2 norm vs. chunk-0 planned peak displacement — showing the
      strong linear link (r = +0.83) between VLM final-token norm and planned motion.

Usage (from ``data/``):
    python plot_pre_exec_latents.py
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEEN4 = {"banana", "pouch", "plush", "toy"}


def auroc(y: np.ndarray, s: np.ndarray) -> float:
    pos = s[y == 1]
    neg = s[y == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    return float(
        ((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
        / (len(pos) * len(neg))
    )


def best_youden_threshold(y: np.ndarray, vals: np.ndarray) -> tuple[float, float, float]:
    best_j, best_t, best_tpr, best_fpr = -1.0, 0.0, 0.0, 0.0
    for t in np.unique(vals):
        pred = (vals >= t).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        tn = int(((pred == 0) & (y == 0)).sum())
        tpr = tp / max(tp + fn, 1)
        fpr = fp / max(fp + tn, 1)
        if tpr - fpr > best_j:
            best_j, best_t, best_tpr, best_fpr = tpr - fpr, float(t), tpr, fpr
    return best_t, best_tpr, best_fpr


def pca_project(x: np.ndarray, n_comp: int = 6) -> tuple[np.ndarray, np.ndarray]:
    xc = x - x.mean(axis=0, keepdims=True)
    u, s, _ = np.linalg.svd(xc, full_matrices=False)
    var_exp = (s ** 2) / (s ** 2).sum()
    return u[:, :n_comp] * s[:n_comp], var_exp[:n_comp]


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Pi0.5 pre-exec latent geometry.")
    parser.add_argument("--in-dir", default="results/vla/pre_exec_diagnostic")
    parser.add_argument(
        "--out",
        default="results/vla/pre_exec_diagnostic/eval_report/fig_pre_exec_latent_geometry.png",
    )
    args = parser.parse_args()

    in_dir = Path(args.in_dir)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with (in_dir / "features_physical.csv").open("r", newline="") as f:
        rows = list(csv.DictReader(f))
    npz = np.load(in_dir / "features_latents.npz", allow_pickle=False)

    # Categorise every episode
    cats = []
    for r in rows:
        obj = r["object_type"]
        no_move = float(r["no_move_frac"])
        if r["Success"].upper() == "TRUE":
            cats.append("succ_c0_pause" if no_move >= 0.5 else "succ_move")
        elif r["manual_label"].lower() == "oscillation":
            cats.append("oscillation")
        elif r["oscillation_class"].lower() == "zero_movement":
            cats.append("seen_stall" if obj in SEEN4 else "ood_stall")
        else:
            cats.append("other_moving_fail")
    cats = np.array(cats)

    is_stall = np.isin(cats, ["seen_stall", "ood_stall"])
    is_succ = np.isin(cats, ["succ_move", "succ_c0_pause"])
    is_mov_fail = np.isin(cats, ["other_moving_fail", "oscillation"])
    peak_disp = np.array([float(r["peak_disp_mean"]) for r in rows])
    no_move = np.array([float(r["no_move_frac"]) for r in rows])
    c0_still = (no_move >= 0.5).astype(int)

    # PCA for vlm_lang_last and expert_t1_mean
    x_ll = npz["vlm_lang_last"].astype(np.float64)
    pcs_ll, var_ll = pca_project(x_ll, n_comp=6)
    # Orient PC1 so higher = stall, PC3 so higher = moving_fail
    if pcs_ll[is_stall, 0].mean() < pcs_ll[~is_stall, 0].mean():
        pcs_ll[:, 0] *= -1
    if pcs_ll[is_mov_fail, 2].mean() < pcs_ll[is_succ, 2].mean():
        pcs_ll[:, 2] *= -1

    x_e1 = npz["expert_t1_mean"].astype(np.float64)
    pcs_e1, var_e1 = pca_project(x_e1, n_comp=6)
    if pcs_e1[is_stall, 0].mean() < pcs_e1[~is_stall, 0].mean():
        pcs_e1[:, 0] *= -1
    if pcs_e1[is_mov_fail, 4].mean() < pcs_e1[is_succ, 4].mean():
        pcs_e1[:, 4] *= -1

    norms_ll = np.linalg.norm(x_ll, axis=1)

    # Compute thresholds and stats
    thr_ll, tpr_ll, fpr_ll = best_youden_threshold(is_stall.astype(int), pcs_ll[:, 0])
    thr_e1, tpr_e1, fpr_e1 = best_youden_threshold(is_stall.astype(int), pcs_e1[:, 0])
    thr_norm_neg, tpr_nm, fpr_nm = best_youden_threshold(is_stall.astype(int), -norms_ll)
    thr_norm = -thr_norm_neg

    auc_ll_pc1_stall = auroc(is_stall.astype(int), pcs_ll[:, 0])
    auc_ll_pc1_c0 = auroc(c0_still, pcs_ll[:, 0])
    mf_mask = is_succ | is_mov_fail
    auc_ll_pc3_mf = auroc(is_mov_fail[mf_mask].astype(int), pcs_ll[mf_mask, 2])

    auc_e1_pc1_stall = auroc(is_stall.astype(int), pcs_e1[:, 0])
    auc_e1_pc5_mf = auroc(is_mov_fail[mf_mask].astype(int), pcs_e1[mf_mask, 4])

    auc_norm_stall = auroc(is_stall.astype(int), -norms_ll)
    auc_norm_c0 = auroc(c0_still, -norms_ll)
    r_norm_disp = float(np.corrcoef(norms_ll, peak_disp)[0, 1])

    # Cosine similarity of seen_stall vs ood_stall shift vectors in expert_t1_mean
    xs_e1 = (x_e1 - x_e1.mean(0)) / (x_e1.std(0) + 1e-6)
    c_ok = xs_e1[is_succ].mean(0)
    d_seen = xs_e1[cats == "seen_stall"].mean(0) - c_ok
    d_ood = xs_e1[cats == "ood_stall"].mean(0) - c_ok
    cos_e1 = float(np.dot(d_seen, d_ood) / (np.linalg.norm(d_seen) * np.linalg.norm(d_ood)))

    # Palette & marker styles
    styles = [
        ("succ_move",         f"Success (moving at t=0, n={(cats=='succ_move').sum()})",         "#2b8cbe", "o", 42, 0.78, "white", 0.5),
        ("succ_c0_pause",     f"Success (paused at t=0, n={(cats=='succ_c0_pause').sum()})",     "#a6bddb", "o", 52, 0.95, "#08519c", 1.3),
        ("other_moving_fail", f"Moving fail (n={(cats=='other_moving_fail').sum()})",            "#fe9929", "s", 42, 0.85, "white", 0.5),
        ("oscillation",       f"Oscillation (n={(cats=='oscillation').sum()})",                  "#88419d", "D", 50, 0.92, "white", 0.6),
        ("seen_stall",        f"Seen stall: banana/pouch (n={(cats=='seen_stall').sum()})",      "#e31a1c", "^", 62, 0.90, "white", 0.5),
        ("ood_stall",         f"OOD stall: unseen nouns (n={(cats=='ood_stall').sum()})",        "#99000d", "X", 64, 0.90, "white", 0.5),
    ]

    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, axes = plt.subplots(2, 2, figsize=(14.5, 10.5), dpi=180)
    ax_a, ax_b = axes[0]
    ax_c, ax_d = axes[1]

    # --- Panel A: vlm_lang_last PC1 vs PC3 ---
    for key, label, col, mk, sz, alpha, ec, lw in styles:
        m = cats == key
        ax_a.scatter(
            pcs_ll[m, 0], pcs_ll[m, 2],
            c=col, marker=mk, s=sz, alpha=alpha, edgecolors=ec, linewidths=lw, label=label, zorder=3,
        )
    ax_a.axvline(0.0, color="#888888", ls=":", lw=1.1, zorder=1)
    ax_a.axvline(thr_ll, color="#b2182b", ls="--", lw=1.6, zorder=4)
    ax_a.axvspan(thr_ll, pcs_ll[:, 0].max() + 3, color="#fee5d9", alpha=0.35, zorder=0)
    ax_a.text(
        pcs_ll[:, 0].max() + 1.2, ax_a.get_ylim()[1] * 0.93,
        f"Stall thr = {thr_ll:+.2f}\n(95.2% recall)",
        color="#99000d", fontsize=8.8, fontweight="bold", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#fb6a4a", alpha=0.88, lw=0.8),
        zorder=6,
    )
    ax_a.set_title(
        f"(A) VLM Final Token (vlm_lang_last): PC1 vs PC3\n"
        f"PC1 stall AUROC={auc_ll_pc1_stall:.3f} (chunk-0 still={auc_ll_pc1_c0:.3f}) | PC3 mov-fail AUROC={auc_ll_pc3_mf:.3f}"
    )
    ax_a.set_xlabel(f"PC1 ({100*var_ll[0]:.1f}% var) — Move  ◄───────►  Stay Still / Stall")
    ax_a.set_ylabel(f"PC3 ({100*var_ll[2]:.1f}% var) — Success vs Moving Fail")
    ax_a.grid(True, alpha=0.22, lw=0.7)

    # --- Panel B: expert_t1_mean PC1 vs PC5 ---
    for key, label, col, mk, sz, alpha, ec, lw in styles:
        m = cats == key
        ax_b.scatter(
            pcs_e1[m, 0], pcs_e1[m, 4],
            c=col, marker=mk, s=sz, alpha=alpha, edgecolors=ec, linewidths=lw, zorder=3,
        )
    ax_b.axvline(thr_e1, color="#b2182b", ls="--", lw=1.6, zorder=4)
    ax_b.axvspan(thr_e1, pcs_e1[:, 0].max() + 0.12, color="#fee5d9", alpha=0.35, zorder=0)
    # Draw arrows from success centroid to seen_stall and ood_stall centroids
    c_s = np.array([pcs_e1[cats == "succ_move", 0].mean(), pcs_e1[cats == "succ_move", 4].mean()])
    c_ss = np.array([pcs_e1[cats == "seen_stall", 0].mean(), pcs_e1[cats == "seen_stall", 4].mean()])
    c_os = np.array([pcs_e1[cats == "ood_stall", 0].mean(), pcs_e1[cats == "ood_stall", 4].mean()])
    ax_b.annotate(
        "", xy=c_ss, xytext=c_s,
        arrowprops=dict(arrowstyle="-|>", color="#e31a1c", lw=2.0, shrinkA=2, shrinkB=4),
        zorder=5,
    )
    ax_b.annotate(
        "", xy=c_os, xytext=c_s,
        arrowprops=dict(arrowstyle="-|>", color="#67000d", lw=2.0, ls="--", shrinkA=2, shrinkB=4),
        zorder=5,
    )
    ax_b.text(
        pcs_e1[:, 0].max() + 0.06, ax_b.get_ylim()[1] * 0.93,
        f"Stall thr = {thr_e1:+.2f}\nseen vs OOD stall\ncos = {cos_e1:+.3f}",
        color="#99000d", fontsize=8.8, fontweight="bold", ha="right", va="top",
        bbox=dict(boxstyle="round,pad=0.28", fc="white", ec="#fb6a4a", alpha=0.88, lw=0.8),
        zorder=6,
    )
    ax_b.set_title(
        f"(B) Action Expert Pre-ODE (expert_t1_mean): PC1 vs PC5\n"
        f"PC1 stall AUROC={auc_e1_pc1_stall:.3f} | PC5 mov-fail AUROC={auc_e1_pc5_mf:.3f}"
    )
    ax_b.set_xlabel(f"PC1 ({100*var_e1[0]:.1f}% var) — Move  ◄───────►  Stay Still / Stall")
    ax_b.set_ylabel(f"PC5 ({100*var_e1[4]:.1f}% var) — Success vs Moving Fail")
    ax_b.grid(True, alpha=0.22, lw=0.7)

    # --- Panel C: Stacked Histogram along vlm_lang_last PC1 ---
    bins = np.linspace(pcs_ll[:, 0].min() - 1, pcs_ll[:, 0].max() + 1, 22)
    hist_groups = [
        ("succ_move", "Success (moving at t=0)", "#2b8cbe"),
        ("other_moving_fail", "Moving fail", "#fe9929"),
        ("oscillation", "Oscillation", "#88419d"),
        ("succ_c0_pause", "Success (paused at t=0)", "#a6bddb"),
        ("seen_stall", "Seen stall (banana/pouch)", "#e31a1c"),
        ("ood_stall", "OOD stall (unseen nouns)", "#99000d"),
    ]
    data_hist = [pcs_ll[cats == k, 0] for k, _, _ in hist_groups]
    cols_hist = [c for _, _, c in hist_groups]
    ax_c.hist(data_hist, bins=bins, stacked=True, color=cols_hist, edgecolor="white", linewidth=0.6, alpha=0.92, zorder=3)
    ax_c.axvline(0.0, color="#666666", ls=":", lw=1.2, zorder=4)
    ax_c.axvline(thr_ll, color="#b2182b", ls="--", lw=1.8, zorder=5)
    ymax_c = ax_c.get_ylim()[1]
    ax_c.text(
        -19.0, ymax_c * 0.88,
        "PC1 < 0:\n0 / 63 stalls",
        ha="center", va="top", fontsize=9.2, fontweight="bold",
        color="#1b5e20", bbox=dict(boxstyle="round,pad=0.3", fc="#edf8e9", ec="#74c476", lw=0.9),
    )
    ax_c.text(
        thr_ll + 1.2, ymax_c * 0.88,
        f"PC1 ≥ {thr_ll:+.2f}:\n60/63 stalls (95.2%)\nNote: light-blue bars are\nsuccesses paused at t=0",
        ha="left", va="top", fontsize=8.6,
        color="#67000d", bbox=dict(boxstyle="round,pad=0.3", fc="#fff5f0", ec="#fb6a4a", lw=0.9),
    )
    ax_c.set_title("(C) Distribution Along vlm_lang_last PC1 (All 227 Episodes)")
    ax_c.set_xlabel("vlm_lang_last PC1 coordinate  (Move ◄───► Stay Still / Stall)")
    ax_c.set_ylabel("Episode count")
    ax_c.grid(True, axis="y", alpha=0.25, lw=0.7)

    # --- Panel D: ||vlm_lang_last||_2 norm vs peak_disp_mean ---
    for key, label, col, mk, sz, alpha, ec, lw in styles:
        m = cats == key
        ax_d.scatter(
            peak_disp[m], norms_ll[m],
            c=col, marker=mk, s=sz, alpha=alpha, edgecolors=ec, linewidths=lw, zorder=3,
        )
    ax_d.axhline(thr_norm, color="#b2182b", ls="--", lw=1.6, zorder=4)
    ax_d.axhspan(norms_ll.min() - 1.5, thr_norm, color="#fee5d9", alpha=0.35, zorder=0)
    ax_d.text(
        peak_disp.max() * 0.98, thr_norm - 0.5,
        f"||vlm_lang_last||₂ ≤ {thr_norm:.2f}\n(92.1% stall recall, no PCA needed)",
        ha="right", va="top", fontsize=8.8, fontweight="bold", color="#99000d",
    )
    ax_d.set_title(
        f"(D) VLM Final-Token Norm vs. Chunk-0 Planned Motion\n"
        f"Pearson r = {r_norm_disp:+.3f} | Stall AUROC={auc_norm_stall:.3f} (chunk-0 still={auc_norm_c0:.3f})"
    )
    ax_d.set_xlabel("Chunk-0 planned peak joint displacement (deg, mean over 16 seeds)")
    ax_d.set_ylabel("||vlm_lang_last||₂  (VLM final token L2 norm)")
    ax_d.grid(True, alpha=0.22, lw=0.7)

    # Shared legend at top
    handles, labels = ax_a.get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", ncol=3, frameon=True, fancybox=True,
        facecolor="#fafafa", edgecolor="#cccccc", fontsize=9.3,
        bbox_to_anchor=(0.5, 0.975),
    )
    fig.suptitle(
        "Pi0.5 Pre-Execution Latent Geometry (t = 0, N = 227 Episodes): Stalls vs. Moving Failures",
        fontsize=13.5, fontweight="bold", y=0.998,
    )
    plt.tight_layout(rect=[0.0, 0.0, 1.0, 0.915])
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    print(f"Saved figure to {out_path}")


if __name__ == "__main__":
    main()
