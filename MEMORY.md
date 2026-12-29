# Project Memory — `vla_research`

> Living project memory for Antigravity sessions. Keep entries concise, factual, and dated.

---

## Current Focus

- **Active Branch:** `main` (`feature/pre-exec-failure-diagnostic` merged in `cd2bec8`; `data/` reorganized in `fcb2d82`)
- **Research Direction:** Pre-execution failure diagnostic (`t=0`, before arm motion) completed on 227 episodes (`108` success, `119` failure: `63` `zero_movement`, `49` `other_moving_fail`, `7` `oscillation`). Results point toward **Option 2 (Latent Connector / Soft-Prompt Fusion)** over Option 3 (Best-of-K Flow-Guidance / Reranking), using the P+L failure predictor as an auxiliary reward / curriculum signal.
- **Diagnostic Pipeline (`data/eval/vla/` & `data/analysis/`):**
  1. `data/eval/vla/vla_pre_exec_extract.py` (GPU, inside `lerobot-so101` on `optatum`) — replays `t=0` observations from `vla_failure_test/` and extracts Block P (multi-seed action-chunk kinematics/FK/dispersion) + Block L (PaliGemma VLM prefix 2048-d + Action-Expert `action_out_proj` pre/post-ODE hidden states).
  2. `data/eval/vla/vla_pre_exec_eval.py` (CPU) — 5-fold stratified CV for binary failure prediction, failure-mode separation, and Best-of-K seed diversity triage (`data/results/vla/pre_exec_diagnostic/eval_report/`).
  3. `data/analysis/plot_pre_exec_latents.py` — visualization of pre-execution latent space and separation.

---

## Completed Milestones & Key Results

- **Pre-Execution Failure Diagnostic (227 episodes, `ac081c4`, `data/results/vla/pre_exec_diagnostic/eval_report/diagnostic_report.md`):**
  - **Binary failure prediction (5-fold CV):** Best AUROC **0.808**, AUPRC **0.832**, TPR@5%FPR **0.529**, Bal Acc **0.766** via `P+L_late (L_expert_t0_mean_logreg)` (vs `L_expert_t0_mean_logreg` 0.797 AUROC, `P_logreg` 0.724 AUROC).
  - **Multi-class mode separation:** Macro-F1 **0.484** (`L_only`), strong on `zero_movement` (F1 0.84–0.86) and `success` (0.67–0.68), weak on `oscillation` (0.00–0.15, N=7) and `other_moving_fail` (0.32–0.35).
  - **Option 3 vs Option 2 (Best-of-K Seed Diversity):** **0.0%** multimodal EE (>=5 cm) across all modes (median EE gap 1.2–1.3 cm on moving failures, 0.27 cm on `zero_movement`). Failed modes appear unimodally collapsed in frozen Pi0.5 → **prioritise Option 2 (Latent Connector / Soft-Prompt Fusion)**.
- **Real-Robot Preference Evaluation (48 trials, `ant0nh/pi05_500_30k` + `Qwen3-VL-8B`):**
  - Baseline (VLA only): **10/48 (21%)** — Omission 0/12, Sequencing 0/10, Conditional 2/12, Quantity 8/14
  - Full VLM + VLA system: **36/48 (75%)** — Omission 11/12, Sequencing 5/10, Conditional 8/12, Quantity 12/14
  - Human oracle: **42/48 (88%)** — Omission 10/12, Sequencing 7/10, Conditional 12/12, Quantity 13/14
- **Stable VLM Pipeline (`0b20a08`–`a3da5b2`):** Integrated live grasp monitor into orchestrator, added offline test suites (`vlm_*_test.py`), poster/headline figures (`plot_pref_category.py`), and browser GUIs.
- **Repo Restructure (`73161dc`, `fcb2d82`):** Promoted `lerobot_so101/` to repo root and reorganized `data/` into `runtime/`, `eval/`, `analysis/`, `tools/`, `assets/`, `results/`, and `figures/`.

---

## Key Architectural Decisions

- **Fast Policy Server (`fast_policy_server.py`):** Bypasses Pi0.5's redundant random weight initialization before loading checkpoints, reducing startup from ~185 s to ~15 s.
- **Hybrid Final Evaluation:** VLM extracts object locations and instruction requirements; deterministic Python code performs the before/after comparison (more reliable than pure VLM yes/no).
- **Grasp Monitor Policy:** Freezes arm when gripper closes, checks front + wrist views; 1st `STOP` triggers a retry, 2nd `STOP` skips the sub-task.

---

## Known Gotchas & Environment Notes

- `lerobot_so101/` paths in older docs/README references now correspond to repo root (`./data/`).
- Raw recordings (`vla_failure_test/`, `runs/`, etc.) are git-ignored and live on the GPU workstation (`optatum`), not in Git.
- Pi0.5 camera names (`left_wrist_0_rgb`, `base_0_rgb`) differ from SO-101 hardware names (`wrist`, `front`).
- Arm calibration IDs are case-sensitive (`kumquat_follower` vs `Kumquat_leader`) and `/dev/ttyACM*` ports can swap.

---

## Open Questions & Next Steps

- [x] Run `vla_pre_exec_extract.py` on `optatum` against `vla_failure_test/` and evaluate with `vla_pre_exec_eval.py` (AUROC 0.808, 0.0% multimodal EE spread → favors Option 2).
- [ ] Optionally tag the 49 moving non-oscillating failures (`--extra-labels`) to separate `wrong_target` vs `other_moving_fail`.
- [ ] Design and prototype **Option 2 (Latent Connector / Soft-Prompt Fusion)** using the P+L pre-exec predictor as an auxiliary reward / curriculum signal.

---

## Session Log

- **2026-12-29:** Bootstrapped `AGENTS.md` and `MEMORY.md` to establish persistent project memory in Antigravity.
- **2026-12-30:** Moved `AGENTS.md` and `MEMORY.md` onto `main` after merging `feature/pre-exec-failure-diagnostic` and reorganizing `data/`; recorded 227-episode pre-exec diagnostic results.
