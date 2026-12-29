#!/usr/bin/env python3
"""Batch pre-execution feature & latent extractor for PI0.5 failure diagnostics.

Replays recorded observations (default: t=0, strictly before arm motion) from
``vla_failure_test/`` episodes listed in ``vla_failure_analysis2/labeling_worklist.csv``
and extracts two complementary pre-execution feature blocks in a single pass per
episode:

  * **Block P (Physical / Action-Chunk Features)** over ``--n-seeds`` flow-matching
    denoising trajectories from a shared cached prefix KV:
      - Multi-seed dispersion: mean/max std, mean/max CV, action magnitude,
        end-effector consistency (URDF FK), joint variance AUC (full / late / all).
      - Movement & stall: peak displacement (mean/std/min/max), no-movement fraction,
        first-step jump ``||a[0] - state||``.
      - Within-chunk kinematics (pre-execution analog of the oscillation rule):
        mean & max per-step speed across the 4 arm joints, fraction of seeds
        exceeding the oscillation velocity/peak gate, major reversals, joint range.
      - Seed-cluster multimodality (for ``wrong_target`` & Option 3 Best-of-K):
        pairwise EE-endpoint spread (mean / p90 / max), 2-means centroid gap,
        2-means silhouette score.
      - Flow-matching ODE geometry: mean/max velocity norm ``||v_t||`` and path
        straightness ratio ``||x_0 - x_1|| / sum(||dt * v_t||)``.

  * **Block L (SAFE-style Latent Features)**:
      - PaliGemma VLM prefix final hidden states (2048-d): mean-pooled full prefix,
        image tokens, language tokens, plus last valid language token.
      - Action-Expert final hidden states (hooked at ``model.action_out_proj`` input):
        mean-pooled across chunk tokens at denoising step 0 (t=1.0, pre-ODE) and
        the final step (t=1/num_steps, post-ODE), averaged across seeds, plus
        across-seed L2 spread.

Outputs (written to ``--out-dir``, default ``pre_exec_diagnostic/``):
  * ``features_physical.csv``  — flat table of worklist labels + Block P scalars
  * ``features_latents.npz``   — aligned latent vectors, unnormalized action chunks
                                 ``(N, K, T, 6)``, and EE trajectories ``(N, K, T, 3)``
  * ``extract_meta.json``      — run config, skipped episodes, and schema summary

Run inside the ``lerobot-so101`` container on ``optatum`` from ``data/``::

    python vla_pre_exec_extract.py \\
        --checkpoint ant0nh/pi05_500_30k \\
        --worklist vla_failure_analysis2/labeling_worklist.csv \\
        --test-dir vla_failure_test \\
        --out-dir pre_exec_diagnostic \\
        --n-seeds 16 --num-steps 10 --dtype bfloat16
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import time
from pathlib import Path

import numpy as np
import torch

from analysis.parse_vla_failure_oscillation import (
    PEAK_THRESHOLD_DEG,
    REVERSAL_THRESHOLD_DEG,
    VEL_THRESHOLD_DEG,
    find_major_reversals,
)
from eval.vla.vla_denoise_consistency import (
    CV_EPS,
    NO_MOVEMENT_THRESHOLD,
    PLANNING_JOINTS,
    _to_4d_additive_mask,
    compute_joint_auc,
    compute_motion_metrics,
    iter_metadata_records,
    load_record_images,
)
from eval.vla.vla_embedding_utils import (
    build_preprocessor,
    extract_vlm_hidden_states,
    load_policy,
    pool_embeddings,
    pool_region,
    prepare_inputs,
    prepare_inputs_stateful_multi,
)
from analysis.vla_plots import JOINT_NAMES, _ee_cloud, build_action_unnormalizer, build_kinematics

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("vla_pre_exec_extract")


# --------------------------------------------------------------------------- #
# Prefix encoding (returns BOTH cached KV and VLM last_hidden_state)
# --------------------------------------------------------------------------- #

@torch.no_grad()
def encode_prefix_with_hidden(policy, images, img_masks, tokens, masks):
    """Run the VLM prefix once and return ``(prefix_pad_masks, past_key_values,
    vlm_hidden_states, num_img_tokens)``.

    Tries to read ``last_hidden_state`` directly from ``paligemma_with_expert.forward``
    to avoid a redundant second forward pass; falls back to
    ``extract_vlm_hidden_states`` if the wrapper does not return it.
    """
    from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks

    model = policy.model
    prefix_embs, prefix_pad_masks, prefix_att_masks = model.embed_prefix(
        images, img_masks, tokens, masks
    )
    num_img_tokens = prefix_embs.shape[1] - tokens.shape[1]

    prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
    prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
    model_dtype = next(model.paligemma_with_expert.parameters()).dtype
    prefix_att_2d_masks_4d = _to_4d_additive_mask(prefix_att_2d_masks, model_dtype)

    model.paligemma_with_expert.paligemma.model.language_model.config._attn_implementation = "eager"

    outputs_embeds, past_key_values = model.paligemma_with_expert.forward(
        attention_mask=prefix_att_2d_masks_4d,
        position_ids=prefix_position_ids,
        past_key_values=None,
        inputs_embeds=[prefix_embs, None],
        use_cache=True,
    )

    hidden_states = None
    if isinstance(outputs_embeds, (tuple, list)) and len(outputs_embeds) > 0:
        hidden_states = outputs_embeds[0]
    elif torch.is_tensor(outputs_embeds):
        hidden_states = outputs_embeds

    if hidden_states is None:
        hidden_states, _, _, num_img_tokens = extract_vlm_hidden_states(
            policy, images, img_masks, tokens, masks
        )

    return prefix_pad_masks, past_key_values, hidden_states, num_img_tokens


# --------------------------------------------------------------------------- #
# Cached-KV denoising with action-expert latent capture + ODE diagnostics
# --------------------------------------------------------------------------- #

def _find_action_out_proj(model):
    """Locate the final action-expert projection layer to hook its input."""
    for attr in ("action_out_proj",):
        mod = getattr(model, attr, None)
        if mod is not None:
            return mod
    return None


@torch.no_grad()
def denoise_with_diagnostics(model, prefix_pad_masks, past_key_values,
                             noise, num_steps=10):
    """Run flow-matching ODE integration while capturing:
      - denoised actions ``x_0``
      - ODE velocity norm (mean & max) and path straightness
      - action-expert pre-projection hidden state at step 0 (t=1.0) and
        step num_steps-1 (t=1/num_steps), mean-pooled over the chunk horizon.
    """
    device = noise.device
    bsize = noise.shape[0]
    dt = -1.0 / num_steps
    x_t = noise.clone()
    x_init = noise.clone()

    captured = {"buf": None}
    proj = _find_action_out_proj(model)
    hook_handle = None
    if proj is not None:
        def _pre_hook(_mod, inputs):
            if inputs and torch.is_tensor(inputs[0]):
                captured["buf"] = inputs[0].detach().float().mean(dim=1).squeeze(0).cpu()
        hook_handle = proj.register_forward_pre_hook(_pre_hook)

    expert_t1 = None
    expert_t0 = None
    vel_norms = []
    path_len = 0.0

    try:
        for step in range(num_steps):
            t = 1.0 + step * dt
            time_tensor = torch.tensor(t, dtype=torch.float32, device=device).expand(bsize)
            captured["buf"] = None
            v_t = model.denoise_step(prefix_pad_masks, past_key_values, x_t, time_tensor)
            if step == 0 and captured["buf"] is not None:
                expert_t1 = captured["buf"]
            if step == num_steps - 1 and captured["buf"] is not None:
                expert_t0 = captured["buf"]

            step_vec = dt * v_t
            v_norm = float(v_t.float().norm().item())
            vel_norms.append(v_norm)
            path_len += float(step_vec.float().norm().item())
            x_t = x_t + step_vec
    finally:
        if hook_handle is not None:
            hook_handle.remove()

    chord_len = float((x_t - x_init).float().norm().item())
    straightness = chord_len / max(path_len, 1e-8)

    return x_t, {
        "ode_vel_norm_mean": float(np.mean(vel_norms)),
        "ode_vel_norm_max": float(np.max(vel_norms)),
        "ode_straightness": float(straightness),
        "expert_t1": expert_t1,
        "expert_t0": expert_t0,
    }


# --------------------------------------------------------------------------- #
# Physical & multimodality feature computation (Block P)
# --------------------------------------------------------------------------- #

def _two_means_metrics(points: np.ndarray) -> tuple[float, float]:
    """Deterministic 2-means clustering on ``points`` (K, D) -> (centroid_gap, silhouette).

    Uses the farthest pair of points as deterministic initial centroids so the
    diagnostic is reproducible across runs and requires no scikit-learn dependency
    inside the GPU container.
    """
    k = points.shape[0]
    if k < 4 or not np.all(np.isfinite(points)):
        return float("nan"), float("nan")

    # Pairwise Euclidean distance matrix (K, K)
    diff = points[:, None, :] - points[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    if float(dmat.max()) < 1e-8:
        return 0.0, 0.0

    i0, j0 = np.unravel_index(int(np.argmax(dmat)), dmat.shape)
    c0, c1 = points[i0].copy(), points[j0].copy()
    labels = np.zeros(k, dtype=int)

    for _ in range(25):
        d0 = np.linalg.norm(points - c0, axis=-1)
        d1 = np.linalg.norm(points - c1, axis=-1)
        new_labels = (d1 < d0).astype(int)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        if (labels == 0).any():
            c0 = points[labels == 0].mean(axis=0)
        if (labels == 1).any():
            c1 = points[labels == 1].mean(axis=0)

    n0 = int((labels == 0).sum())
    n1 = int((labels == 1).sum())
    if n0 == 0 or n1 == 0:
        return 0.0, 0.0

    gap = float(np.linalg.norm(c0 - c1))

    # Standard silhouette score for k=2
    sils = []
    for idx in range(k):
        same = labels == labels[idx]
        other = ~same
        if same.sum() <= 1:
            sils.append(0.0)
            continue
        a_i = float(dmat[idx, same].sum() / (same.sum() - 1))
        b_i = float(dmat[idx, other].mean())
        denom = max(a_i, b_i)
        sils.append((b_i - a_i) / denom if denom > 1e-12 else 0.0)
    return gap, float(np.mean(sils))


def _pairwise_spread(points: np.ndarray) -> tuple[float, float, float]:
    """Mean, 90th percentile, and max pairwise Euclidean distance among (K, D)."""
    k = points.shape[0]
    if k < 2 or not np.all(np.isfinite(points)):
        return float("nan"), float("nan"), float("nan")
    diff = points[:, None, :] - points[None, :, :]
    dmat = np.linalg.norm(diff, axis=-1)
    triu = dmat[np.triu_indices(k, k=1)]
    return float(triu.mean()), float(np.percentile(triu, 90)), float(triu.max())


def compute_physical_features(
    stacked_norm: torch.Tensor,
    initial_pose: list[float],
    unnorm,
    kin,
    ode_stats_list: list[dict],
    no_movement_threshold: float = NO_MOVEMENT_THRESHOLD,
) -> tuple[dict, np.ndarray, np.ndarray | None]:
    """Compute all Block P pre-execution features from ``stacked_norm`` (K, T, 6).

    Returns ``(features_dict, real_actions (K, T, 6), ee_cloud (K, T, 3) | None)``.
    """
    # --- Normalized-space dispersion (matches vla_denoise_consistency.py) ---
    per_joint_std = stacked_norm.std(dim=0).mean(dim=0)
    mean_std = float(per_joint_std.mean().item())
    max_std = float(per_joint_std.max().item())

    mean_actions = stacked_norm.mean(dim=0)
    action_magnitude = float(mean_actions[:10].norm(dim=-1).mean().item())
    per_joint_scale = mean_actions.abs().mean(dim=0)
    cv_per_joint = per_joint_std / per_joint_scale.clamp_min(CV_EPS)
    mean_cv = float(cv_per_joint.mean().item())
    max_cv = float(cv_per_joint.max().item())

    # --- Existing motion metrics (peak_disp, no_move_frac, ee_consistency) ---
    motion = compute_motion_metrics(stacked_norm, unnorm, kin, no_movement_threshold)
    ee_cloud = motion.pop("ee_cloud", None)

    if unnorm is not None:
        real = np.asarray(unnorm(stacked_norm), dtype=float)  # (K, T, 6)
    else:
        real = stacked_norm.numpy().astype(float)

    k_seeds, horizon, _ = real.shape
    var_curve = real.var(axis=0)  # (T, 6)
    joint_auc = compute_joint_auc(var_curve, joints=PLANNING_JOINTS, t_start=0)
    joint_auc_late = compute_joint_auc(var_curve, joints=PLANNING_JOINTS, t_start=horizon // 2)
    joint_auc_all = compute_joint_auc(var_curve, joints=list(range(real.shape[-1])), t_start=0)

    # --- Per-seed peak displacement distribution & first-step jump ---
    disp = np.linalg.norm(real - real[:, :1, :], axis=-1)  # (K, T)
    peak_per_seed = disp.max(axis=1)                       # (K,)
    state_arr = np.asarray(initial_pose, dtype=float)[:4]
    first_jump = np.linalg.norm(real[:, 0, :4] - state_arr[None, :], axis=-1)

    # --- Within-chunk kinematics (pre-execution analog of oscillation rule) ---
    # Evaluated on the 4 planning arm joints (shoulder_pan, shoulder_lift,
    # elbow_flex, wrist_flex), matching parse_vla_failure_oscillation.py.
    seed_max_mean_spd = []
    seed_max_peak_spd = []
    seed_high_vel_flag = []
    seed_total_revs = []
    seed_max_range = []
    seed_gripper_delta = []

    for s in range(k_seeds):
        arm = real[s, :, :4]  # (T, 4)
        step_vel = np.abs(np.diff(arm, axis=0))  # (T-1, 4)
        mean_spds = step_vel.mean(axis=0)        # (4,)
        peak_spds = step_vel.max(axis=0)         # (4,)
        ranges = arm.max(axis=0) - arm.min(axis=0)
        revs = sum(
            len(find_major_reversals(arm[:, j], REVERSAL_THRESHOLD_DEG))
            for j in range(4)
        )
        high_vel = any(
            mean_spds[j] >= VEL_THRESHOLD_DEG and peak_spds[j] >= PEAK_THRESHOLD_DEG
            for j in range(4)
        )
        seed_max_mean_spd.append(float(mean_spds.max()))
        seed_max_peak_spd.append(float(peak_spds.max()))
        seed_high_vel_flag.append(1.0 if high_vel else 0.0)
        seed_total_revs.append(float(revs))
        seed_max_range.append(float(ranges.max()))
        seed_gripper_delta.append(float(real[s, :, 5].max() - real[s, :, 5].min()))

    # --- Seed-cluster multimodality (EE endpoints if FK available, else arm endpoints) ---
    if ee_cloud is not None:
        ee_endpoints = ee_cloud[:, -1, :]  # (K, 3)
        ee_mean_sp, ee_p90_sp, ee_max_sp = _pairwise_spread(ee_endpoints)
        ee_gap, ee_sil = _two_means_metrics(ee_endpoints)
    else:
        ee_mean_sp = ee_p90_sp = ee_max_sp = ee_gap = ee_sil = float("nan")

    joint_endpoints = real[:, -1, :4]  # (K, 4)
    jnt_mean_sp, jnt_p90_sp, jnt_max_sp = _pairwise_spread(joint_endpoints)
    jnt_gap, jnt_sil = _two_means_metrics(joint_endpoints)

    # --- Flow-matching ODE geometry ---
    ode_v_mean = float(np.mean([d["ode_vel_norm_mean"] for d in ode_stats_list]))
    ode_v_max = float(np.max([d["ode_vel_norm_max"] for d in ode_stats_list]))
    ode_straight = float(np.mean([d["ode_straightness"] for d in ode_stats_list]))

    feats = {
        # Dispersion
        "mean_std": mean_std,
        "max_std": max_std,
        "mean_cv": mean_cv,
        "max_cv": max_cv,
        "action_magnitude": action_magnitude,
        "ee_consistency": float(motion["ee_consistency"]),
        "joint_auc": joint_auc,
        "joint_auc_late": joint_auc_late,
        "joint_auc_all": joint_auc_all,
        # Movement & stall
        "peak_disp_mean": float(peak_per_seed.mean()),
        "peak_disp_std": float(peak_per_seed.std()),
        "peak_disp_min": float(peak_per_seed.min()),
        "peak_disp_max": float(peak_per_seed.max()),
        "no_move_frac": float(motion["no_move_frac"]),
        "first_step_jump_mean": float(first_jump.mean()),
        "first_step_jump_max": float(first_jump.max()),
        # Within-chunk kinematics (pre-execution oscillation signature)
        "chunk_mean_speed_mean": float(np.mean(seed_max_mean_spd)),
        "chunk_mean_speed_max": float(np.max(seed_max_mean_spd)),
        "chunk_peak_speed_mean": float(np.mean(seed_max_peak_spd)),
        "chunk_peak_speed_max": float(np.max(seed_max_peak_spd)),
        "chunk_frac_high_vel": float(np.mean(seed_high_vel_flag)),
        "chunk_major_rev_mean": float(np.mean(seed_total_revs)),
        "chunk_major_rev_max": float(np.max(seed_total_revs)),
        "chunk_range_mean": float(np.mean(seed_max_range)),
        "chunk_range_max": float(np.max(seed_max_range)),
        "chunk_gripper_delta_mean": float(np.mean(seed_gripper_delta)),
        # Seed-cluster multimodality
        "ee_end_spread_mean": ee_mean_sp,
        "ee_end_spread_p90": ee_p90_sp,
        "ee_end_spread_max": ee_max_sp,
        "ee_end_cluster_gap": ee_gap,
        "ee_end_silhouette_2k": ee_sil,
        "jnt_end_spread_mean": jnt_mean_sp,
        "jnt_end_spread_p90": jnt_p90_sp,
        "jnt_end_spread_max": jnt_max_sp,
        "jnt_end_cluster_gap": jnt_gap,
        "jnt_end_silhouette_2k": jnt_sil,
        # ODE geometry
        "ode_vel_norm_mean": ode_v_mean,
        "ode_vel_norm_max": ode_v_max,
        "ode_straightness": ode_straight,
    }
    return feats, real.astype(np.float32), (
        ee_cloud.astype(np.float32) if ee_cloud is not None else None
    )


# --------------------------------------------------------------------------- #
# Episode resolution & worklist loading
# --------------------------------------------------------------------------- #

def load_worklist(path: Path) -> list[dict]:
    """Load non-empty rows from ``labeling_worklist.csv``."""
    rows = []
    with path.open("r", newline="", errors="replace") as f:
        for r in csv.DictReader(f):
            eid = (r.get("episode_id") or "").strip()
            if not eid:
                continue
            rows.append({k: (v or "").strip() for k, v in r.items() if k})
    return rows


def _has_episode_records(cand: Path) -> bool:
    return (cand / "metadata.jsonl").is_file() or (cand / "actions.csv").is_file()


def resolve_episode_dir(test_dir: Path, row: dict) -> Path | None:
    """Resolve ``episode_id`` (``<object_type>__<NNN_object>``) to a directory
    containing ``metadata.jsonl`` or ``actions.csv``."""
    eid = row["episode_id"]
    if "__" in eid:
        obj, ep_name = eid.split("__", 1)
        cand = test_dir / obj / ep_name
        if _has_episode_records(cand):
            return cand
    obj = row.get("object_type", "")
    if obj:
        cand = test_dir / obj / eid
        if _has_episode_records(cand):
            return cand
    # Fallback: search one level down
    tail = eid.split("__", 1)[-1]
    for fname in ("metadata.jsonl", "actions.csv"):
        for hit in test_dir.glob(f"*/{tail}/{fname}"):
            return hit.parent
    return None


def iter_episode_records(ep_dir: Path):
    """Yield per-chunk observation records from ``metadata.jsonl`` if present,
    else reconstruct them from ``actions.csv`` (one record per unique ``chunk_id``)."""
    if (ep_dir / "metadata.jsonl").is_file():
        yield from iter_metadata_records(ep_dir)
        return

    csv_path = ep_dir / "actions.csv"
    if not csv_path.is_file():
        return

    seen_chunks: set[str] = set()
    with csv_path.open("r", newline="", errors="replace") as f:
        for row in csv.DictReader(f):
            cid = (row.get("chunk_id") or "").strip()
            if cid in seen_chunks:
                continue
            seen_chunks.add(cid)
            images = {}
            for cam, col in (("front", "front_img"), ("wrist", "wrist_img")):
                fname = (row.get(col) or "").strip()
                if fname:
                    images[cam] = fname
            state = [float(row[f"in_{j}.pos"]) for j in JOINT_NAMES]
            ts_raw = (row.get("input_timestep") or "").strip()
            yield {
                "task": (row.get("task") or "").strip(),
                "timestep": int(ts_raw) if ts_raw.isdigit() else len(seen_chunks) - 1,
                "chunk_id": int(cid) if cid.isdigit() else len(seen_chunks),
                "state": state,
                "images": images,
            }


def _load_policy_fast(checkpoint_path: str, device: str, dtype: str):
    """Load PI0.5 without the ~180s throwaway random init (mirrors fast_policy_server.py)."""
    try:
        from transformers.initialization import no_init_weights
    except ImportError:
        return load_policy(checkpoint_path, device, dtype)

    with no_init_weights():
        policy = load_policy(checkpoint_path, device, dtype)

    empty = []
    for name, param in policy.named_parameters():
        if param.numel() == 0:
            continue
        as_float = param.detach().float()
        if not torch.isfinite(as_float).all() or as_float.abs().max().item() == 0.0:
            empty.append(name)
            if len(empty) >= 5:
                break
    if empty:
        raise RuntimeError(
            f"pi05 checkpoint did not load cleanly ({len(empty)}+ zero/non-finite params, e.g. {empty[:5]})"
        )
    return policy


def extract_one_record(
    policy,
    preprocessor,
    unnorm,
    kin,
    images: dict,
    instruction: str,
    initial_pose: list[float],
    n_seeds: int,
    num_steps: int,
    device: str,
    no_movement_threshold: float,
) -> tuple[dict, dict, np.ndarray, np.ndarray | None]:
    """Extract Block P features, Block L latents, real action chunks, and EE cloud."""
    model = policy.model
    config = policy.config
    action_dim = config.output_features["action"].shape[0]
    chunk_size = config.chunk_size
    max_action_dim = config.max_action_dim

    if preprocessor is not None:
        img_t, img_masks, tokens, masks = prepare_inputs_stateful_multi(
            policy, preprocessor, images, instruction, initial_pose, device
        )
    else:
        fallback = images.get("front") or next(iter(images.values()))
        img_t, img_masks, tokens, masks = prepare_inputs(
            policy, fallback, instruction, device
        )

    prefix_pad_masks, past_key_values, vlm_hidden, num_img_tokens = (
        encode_prefix_with_hidden(policy, img_t, img_masks, tokens, masks)
    )

    # --- Block L (VLM prefix hidden states) ---
    vlm_full_mean = pool_embeddings(vlm_hidden, prefix_pad_masks, "mean").squeeze(0).float().cpu().numpy()
    vlm_img_mean = pool_region(vlm_hidden, prefix_pad_masks, 0, num_img_tokens, "mean").squeeze(0).float().cpu().numpy()
    vlm_lang_mean = pool_region(
        vlm_hidden, prefix_pad_masks, num_img_tokens, vlm_hidden.shape[1], "mean"
    ).squeeze(0).float().cpu().numpy()
    vlm_lang_last = pool_region(
        vlm_hidden, prefix_pad_masks, num_img_tokens, vlm_hidden.shape[1], "last"
    ).squeeze(0).float().cpu().numpy()

    # --- Multi-seed cached-KV denoising ---
    actions_list = []
    ode_stats_list = []
    expert_t1_list = []
    expert_t0_list = []

    for seed in range(n_seeds):
        torch.manual_seed(seed)
        if device != "cpu":
            torch.cuda.manual_seed(seed)
        noise = torch.randn(1, chunk_size, max_action_dim, device=device)
        raw_actions, ode_info = denoise_with_diagnostics(
            model, prefix_pad_masks, past_key_values, noise, num_steps=num_steps
        )
        actions_list.append(raw_actions[:, :, :action_dim].float().cpu())
        ode_stats_list.append(ode_info)
        if ode_info["expert_t1"] is not None:
            expert_t1_list.append(ode_info["expert_t1"].numpy())
        if ode_info["expert_t0"] is not None:
            expert_t0_list.append(ode_info["expert_t0"].numpy())

    stacked_norm = torch.cat(actions_list, dim=0)  # (K, T, 6)

    phys_feats, real_actions, ee_cloud = compute_physical_features(
        stacked_norm, initial_pose, unnorm, kin, ode_stats_list, no_movement_threshold
    )

    latents = {
        "vlm_full_mean": vlm_full_mean.astype(np.float32),
        "vlm_img_mean": vlm_img_mean.astype(np.float32),
        "vlm_lang_mean": vlm_lang_mean.astype(np.float32),
        "vlm_lang_last": vlm_lang_last.astype(np.float32),
    }
    if expert_t1_list:
        t1_stack = np.stack(expert_t1_list, axis=0)  # (K, D_exp)
        latents["expert_t1_mean"] = t1_stack.mean(axis=0).astype(np.float32)
        phys_feats["expert_t1_seed_std"] = float(t1_stack.std(axis=0).mean())
    if expert_t0_list:
        t0_stack = np.stack(expert_t0_list, axis=0)  # (K, D_exp)
        latents["expert_t0_mean"] = t0_stack.mean(axis=0).astype(np.float32)
        phys_feats["expert_t0_seed_std"] = float(t0_stack.std(axis=0).mean())

    return phys_feats, latents, real_actions, ee_cloud


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract pre-execution physical chunk features + SAFE-style "
                    "latents from vla_failure_test episodes."
    )
    parser.add_argument("--checkpoint", default="ant0nh/pi05_500_30k",
                        help="PI0.5 checkpoint path or HF repo id")
    parser.add_argument("--worklist", default="results/vla/vla_failure_analysis2/labeling_worklist.csv",
                        help="Canonical labeled worklist CSV")
    parser.add_argument("--test-dir", default="vla_failure_test",
                        help="Root directory of recorded episodes (<object>/<NNN_object>/)")
    parser.add_argument("--out-dir", default="results/vla/pre_exec_diagnostic",
                        help="Output directory for CSV, NPZ, and metadata")
    parser.add_argument("--chunk-indices", type=int, nargs="+", default=[0],
                        help="0-based metadata.jsonl record indices to extract per episode "
                             "(default: [0] = strictly pre-execution t=0)")
    parser.add_argument("--n-seeds", type=int, default=16,
                        help="Number of denoising noise seeds per record (default: 16)")
    parser.add_argument("--num-steps", type=int, default=10,
                        help="Flow-matching ODE denoising steps (default: 10)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16"])
    parser.add_argument("--urdf", default="assets/so101_new_calib.urdf",
                        help="SO-101 URDF for FK end-effector features")
    parser.add_argument("--no-state", action="store_true",
                        help="Disable state conditioning (not recommended)")
    parser.add_argument("--no-movement-threshold", type=float, default=NO_MOVEMENT_THRESHOLD)
    parser.add_argument("--limit", type=int, default=None,
                        help="Process at most N episodes (for quick smoke tests)")
    args = parser.parse_args()

    worklist_path = Path(args.worklist)
    test_dir = Path(args.test_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = load_worklist(worklist_path)
    if args.limit is not None:
        rows = rows[: args.limit]
    log.info("Loaded %d episodes from %s", len(rows), worklist_path)

    log.info("Loading policy %s (dtype=%s, device=%s) ...",
             args.checkpoint, args.dtype, args.device)
    policy = _load_policy_fast(args.checkpoint, args.device, args.dtype)
    preprocessor = None if args.no_state else build_preprocessor(args.checkpoint, policy.config)
    unnorm = build_action_unnormalizer(args.checkpoint, policy.config)
    kin = build_kinematics(args.urdf) if unnorm is not None else None
    log.info("Ready. unnorm=%s, kinematics=%s", unnorm is not None, kin is not None)

    csv_rows: list[dict] = []
    latents_accum: dict[str, list[np.ndarray]] = {}
    actions_accum: list[np.ndarray] = []
    ee_accum: list[np.ndarray] = []
    skipped: list[dict] = []

    t_start = time.time()
    for ep_i, row in enumerate(rows, 1):
        eid = row["episode_id"]
        ep_dir = resolve_episode_dir(test_dir, row)
        if ep_dir is None:
            log.warning("[%d/%d] %s: episode dir (metadata.jsonl / actions.csv) not found under %s",
                        ep_i, len(rows), eid, test_dir)
            skipped.append({"episode_id": eid, "reason": "missing_dir"})
            continue

        records = list(iter_episode_records(ep_dir))
        if not records:
            skipped.append({"episode_id": eid, "reason": "empty_metadata"})
            continue

        for c_idx in args.chunk_indices:
            if c_idx >= len(records):
                skipped.append({"episode_id": eid, "chunk_idx": c_idx, "reason": "chunk_oob"})
                continue
            rec = records[c_idx]
            images = load_record_images(ep_dir, rec)
            if images is None:
                skipped.append({"episode_id": eid, "chunk_idx": c_idx, "reason": "missing_image"})
                continue

            t0 = time.time()
            try:
                phys, lats, real_act, ee_cloud = extract_one_record(
                    policy=policy,
                    preprocessor=preprocessor,
                    unnorm=unnorm,
                    kin=kin,
                    images=images,
                    instruction=rec["task"],
                    initial_pose=rec["state"],
                    n_seeds=args.n_seeds,
                    num_steps=args.num_steps,
                    device=args.device,
                    no_movement_threshold=args.no_movement_threshold,
                )
            except Exception as exc:  # noqa: BLE001
                log.exception("[%d/%d] %s (chunk %d) failed: %s", ep_i, len(rows), eid, c_idx, exc)
                skipped.append({"episode_id": eid, "chunk_idx": c_idx, "reason": str(exc)})
                continue

            out_row = {
                "episode_id": eid,
                "chunk_idx": c_idx,
                "timestep": rec.get("timestep", c_idx),
                "object_type": row.get("object_type", ""),
                "task": rec.get("task", ""),
                "Success": row.get("Success", ""),
                "manual_label": row.get("manual_label", ""),
                "oscillation_class": row.get("oscillation_class", ""),
                "rule_flag": row.get("rule_flag", ""),
                "existing_label": row.get("existing_label", ""),
            }
            out_row.update(phys)
            csv_rows.append(out_row)

            for k, v in lats.items():
                latents_accum.setdefault(k, []).append(v)
            actions_accum.append(real_act)
            if ee_cloud is not None:
                ee_accum.append(ee_cloud)

            elapsed = time.time() - t0
            log.info(
                "[%d/%d] %s (c=%d) | Success=%-5s | mean_std=%.4f peak_disp=%.1f "
                "no_move=%.0f%% ee_gap=%.3f (%.1fs)",
                ep_i, len(rows), eid, c_idx, out_row["Success"],
                phys["mean_std"], phys["peak_disp_mean"],
                100.0 * phys["no_move_frac"],
                phys["ee_end_cluster_gap"] if not math.isnan(phys["ee_end_cluster_gap"]) else -1.0,
                elapsed,
            )

    if not csv_rows:
        log.error("No records were extracted. Check --test-dir and --worklist.")
        return

    # --- Write flat CSV ---
    csv_path = out_dir / "features_physical.csv"
    fieldnames = list(csv_rows[0].keys())
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)
    log.info("Wrote %d rows to %s", len(csv_rows), csv_path)

    # --- Write aligned NPZ ---
    npz_payload = {
        "episode_id": np.array([r["episode_id"] for r in csv_rows]),
        "chunk_idx": np.array([r["chunk_idx"] for r in csv_rows], dtype=np.int32),
        "actions_real": np.stack(actions_accum, axis=0),  # (N, K, T, 6)
    }
    for k, arrs in latents_accum.items():
        if len(arrs) == len(csv_rows):
            npz_payload[k] = np.stack(arrs, axis=0)
    if len(ee_accum) == len(csv_rows):
        npz_payload["ee_trajectories"] = np.stack(ee_accum, axis=0)  # (N, K, T, 3)

    npz_path = out_dir / "features_latents.npz"
    np.savez_compressed(npz_path, **npz_payload)
    log.info("Wrote latent + trajectory bundle to %s (keys=%s)",
             npz_path, sorted(npz_payload.keys()))

    meta = {
        "checkpoint": args.checkpoint,
        "worklist": str(worklist_path),
        "test_dir": str(test_dir),
        "chunk_indices": args.chunk_indices,
        "n_seeds": args.n_seeds,
        "num_steps": args.num_steps,
        "dtype": args.dtype,
        "n_extracted": len(csv_rows),
        "n_skipped": len(skipped),
        "skipped": skipped,
        "elapsed_s": round(time.time() - t_start, 2),
        "npz_keys": sorted(npz_payload.keys()),
    }
    (out_dir / "extract_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    log.info("Done in %.1fs (%d extracted, %d skipped).",
             meta["elapsed_s"], meta["n_extracted"], meta["n_skipped"])


if __name__ == "__main__":
    main()
