# AGENTS.md — Dual-System VLM + VLA Control on SO-101

This repository contains the real-robot control stack, evaluation harness, and failure-diagnostic research for a dual-system **VLM (`Qwen3-VL-8B`) + VLA (`Pi0.5`)** thesis project on the **SO-101** robot arm.

> **Persistent Memory:** For current research status, active experiments, decisions, and session history, read [MEMORY.md](./MEMORY.md). Update `MEMORY.md` whenever a major milestone, experiment result, or architectural decision is completed.

---

## Repository Layout

- `Dockerfile`, `docker-compose.yml` — CUDA 12.6 + Ubuntu 24.04 + Python 3.12 container (`lerobot-so101`) with `lerobot` (`feetech`, `dataset`, `pi`, `async`, `training`), `vllm`, `qwen-vl-utils`, `pyrealsense2`, `placo`, and `openpi-client`.
- `data/` — Mounted to `/workspace` inside the container (with `PYTHONPATH=/workspace`), organized into:
  - `data/runtime/` — Core real-robot system (`vlm_robot_orchestrator.py`, `orchestrator_gui.py` on `:7860`, `robot_client_loop.py`, `client_loop_gui.py` on `:7861`, `fast_policy_server.py`, `gui_common.py`) and VLM stack (`vlm.py`, `vlm_core.py`, `vlm_monitor_live.py`, `vlm_server.py`, `vlm_client.py`).
  - `data/eval/live/` — Live robot preference evaluations (`vla_preference_eval_live.py`, `vlm_preference_eval_live.py`, `vla_preference_oracle_live.py`).
  - `data/eval/vlm/` — Offline VLM component benchmarks (`vlm_decompose_test.py`, `vlm_monitor_test.py`, `vlm_subtask_eval_test.py`, `vlm_final_eval_test.py`) and `diagnostics/`.
  - `data/eval/vla/` — Offline VLA failure diagnostics & embeddings (`vla_pre_exec_extract.py`, `vla_pre_exec_eval.py`, `vla_denoise_consistency.py`, `vla_embedding_utils.py`, `vla_embedding_comp.py`, `vla_preference_baseline.py`, `vla_motion_metrics.py`).
  - `data/analysis/` — Episode/oscillation parsers (`parse_vla_failure_oscillation.py`, `parse_episodes.py`, `parse_pouch_episodes.py`) and plotting scripts (`plot_pre_exec_latents.py`, `plot_pref_category.py`, `vla_plots.py`, etc.).
  - `data/tools/` — Standalone hardware/dataset utilities (`calibrate.py`, `teleop.py`, `test_camera.py`, etc.) and `legacy/` prototypes (`gemma_core.py`, `qwen8b.py`, `pi05_client.py`).
  - `data/assets/` — Robot URDF (`so101_new_calib.urdf`) and curated VLM benchmark manifests.
  - `data/results/` — Tracked experiment summaries under `preference/`, `vlm/`, and `vla/` (including `vla/pre_exec_diagnostic/`).
  - `data/figures/` — Curated thesis/poster figures and panel-generation scripts.

---

## System Architecture

```text
high-level instruction
  → VLM (Qwen3-VL-8B): identify objects & decompose into sub-task queue
  → VLA (Pi0.5 via lerobot async inference): execute one episode per sub-task
      └─ VLM Grasp Monitor: freezes arm on gripper close, checks front + wrist views;
         STOP ends episode (1 retry; 2nd STOP skips sub-task)
  → VLM Sub-task Eval: judge episode clip → retry on failure
  → VLM Final Eval: compare before/after scene; VLM extracts locations/requirements,
    deterministic code performs the comparison → replan another round if unsatisfied
```

---

## Hardware, Environment & Runtime Conventions

- **Execution Environment:** Real-robot and GPU scripts run inside the `lerobot-so101` Docker container from `/workspace` (bind-mounted from `./data`). Pure CPU offline analysis scripts (e.g., `vla_pre_exec_eval.py`, plotting scripts) can run locally.
- **Default Models:**
  - VLM: `Qwen/Qwen3-VL-8B-Instruct`
  - VLA checkpoint: `ant0nh/pi05_500_30k` (`--policy_type=pi05`, `--actions_per_chunk=50`, `--chunk_size_threshold=0.95`)
- **Robot & Camera Conventions:**
  - Arm IDs are **case-sensitive** (`kumquat_follower`, `Kumquat_leader`) and select calibration files.
  - Serial ports (`/dev/ttyACM0`, `/dev/ttyACM1`) can swap on reconnect—verify before moving hardware.
  - Hardware cameras: `wrist` (OpenCV USB) and `front` (Intel RealSense). Pi0.5 expects `left_wrist_0_rgb` and `base_0_rgb` internally.
  - Container user `appuser` defaults to `UID=1002 / GID=1002` to avoid root-owned files in `./data`.
- **Safety:** Never send unsolicited motion commands to a physical robot. Web GUIs bind to `127.0.0.1` by default.

---

## Git & Data Hygiene

- **Track:** Source code, configs, JSON/CSV/Markdown result summaries, and curated figures (`data/figures/**`, `data/**/fig_*.png`).
- **Do NOT commit:** Raw recordings (`data/runs/`, `data/vla_failure_test/`, `data/**/episodes/`, `data/**/actions/`), bulky artifacts (`*.png` outside curated figures, `*.npy`, `*.mp4`, `*.log`, `*.gz`), `.env`, or `data/outputs/` / `data/.cache/`.

---

## Working Guidelines for Agents

1. **Check `MEMORY.md` first** when the user asks about project context, experiment status, or next steps.
2. **Preserve CLI compatibility** across evaluation and orchestration scripts (`vlm_robot_orchestrator.py`, `fast_policy_server.py`, `vla_pre_exec_*.py`).
3. **Reuse shared utilities** (`vla_embedding_utils.py`, `vla_denoise_consistency.py`, `vla_motion_metrics.py`, `parse_vla_failure_oscillation.py`, `vlm_core.py`, `gui_common.py`) rather than duplicating logic.
4. **Keep `MEMORY.md` updated** concisely after completing notable experiments, bug fixes, or design decisions.
