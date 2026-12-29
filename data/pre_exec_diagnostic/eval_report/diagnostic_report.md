# Pre-Execution Failure Prediction & Option 3 vs Option 2 Diagnostic

- **Episodes evaluated:** 227 (`Success=TRUE`: 108, `Success=FALSE`: 119)
- **Mode distribution:** {np.str_('oscillation'): 7, np.str_('other_moving_fail'): 49, np.str_('success'): 108, np.str_('zero_movement'): 63}

## 1. Binary Pre-Execution Failure Prediction (5-fold Stratified CV)

| Model | AUROC | AUPRC | TPR@5%FPR | TPR@10%FPR | Bal Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| P+L_late (L_expert_t0_mean_logreg) | 0.808 | 0.832 | 0.529 | 0.597 | 0.766 |
| L_expert_t0_mean_logreg | 0.797 | 0.833 | 0.420 | 0.487 | 0.792 |
| L_expert_t1_mean_logreg | 0.793 | 0.822 | 0.353 | 0.521 | 0.747 |
| L_vlm_lang_mean_logreg | 0.790 | 0.813 | 0.294 | 0.412 | 0.758 |
| L_vlm_lang_last_logreg | 0.785 | 0.810 | 0.387 | 0.521 | 0.730 |
| P+L_early (expert_t0_mean) | 0.774 | 0.762 | 0.168 | 0.487 | 0.729 |
| P+L_ood_late (L_vlm_lang_last_safe_knn) | 0.769 | 0.769 | 0.261 | 0.462 | 0.732 |
| L_vlm_full_mean_logreg | 0.768 | 0.793 | 0.395 | 0.538 | 0.741 |
| L_vlm_img_mean_logreg | 0.762 | 0.790 | 0.345 | 0.571 | 0.740 |
| L_vlm_lang_last_safe_knn | 0.737 | 0.723 | 0.076 | 0.378 | 0.714 |
| P_logreg | 0.724 | 0.685 | 0.067 | 0.168 | 0.729 |
| L_vlm_lang_last_safe_maha | 0.683 | 0.645 | 0.067 | 0.118 | 0.678 |
| L_vlm_lang_mean_safe_knn | 0.676 | 0.631 | 0.017 | 0.235 | 0.654 |
| L_vlm_full_mean_safe_knn | 0.639 | 0.651 | 0.218 | 0.277 | 0.631 |
| L_vlm_img_mean_safe_knn | 0.638 | 0.650 | 0.235 | 0.269 | 0.622 |
| L_expert_t0_mean_safe_maha | 0.579 | 0.561 | 0.008 | 0.109 | 0.590 |
| L_expert_t0_mean_safe_knn | 0.567 | 0.559 | 0.042 | 0.118 | 0.582 |
| L_expert_t1_mean_safe_knn | 0.557 | 0.554 | 0.034 | 0.143 | 0.575 |
| L_expert_t1_mean_safe_maha | 0.536 | 0.527 | 0.008 | 0.059 | 0.564 |
| L_vlm_full_mean_safe_maha | 0.482 | 0.494 | 0.017 | 0.042 | 0.534 |
| L_vlm_img_mean_safe_maha | 0.481 | 0.495 | 0.017 | 0.042 | 0.522 |
| L_vlm_lang_mean_safe_maha | 0.442 | 0.472 | 0.000 | 0.017 | 0.512 |

### Top 12 Single Physical Features (univariate AUROC)

| Feature (direction) | AUROC |
| --- | ---: |
| `chunk_gripper_delta_mean (-)` | 0.745 |
| `no_move_frac (+)` | 0.725 |
| `peak_disp_min (-)` | 0.722 |
| `chunk_range_mean (-)` | 0.715 |
| `peak_disp_mean (-)` | 0.714 |
| `chunk_range_max (-)` | 0.712 |
| `expert_t1_seed_std (-)` | 0.709 |
| `peak_disp_max (-)` | 0.705 |
| `chunk_mean_speed_mean (-)` | 0.703 |
| `chunk_peak_speed_mean (-)` | 0.692 |
| `mean_std (-)` | 0.689 |
| `chunk_mean_speed_max (-)` | 0.688 |

## 2. Multi-Class Failure-Mode Separation (5-fold Stratified CV)

| Model | Macro-F1 | Per-class F1 |
| --- | ---: | --- |
| P_only | 0.469 | `oscillation`=0.15, `other_moving_fail`=0.35, `success`=0.61, `zero_movement`=0.77 |
| L_only (expert_t0_mean) | 0.484 | `oscillation`=0.07, `other_moving_fail`=0.35, `success`=0.67, `zero_movement`=0.84 |
| P+L (expert_t0_mean) | 0.465 | `oscillation`=0.00, `other_moving_fail`=0.32, `success`=0.68, `zero_movement`=0.86 |

## 3. Option 3 vs Option 2 Support Test (Best-of-K Seed Diversity)

| Mode | N | Has Moving Seed | Multimodal EE (>=5 cm) | Median EE Gap (m) | Has Calm Seed |
| --- | ---: | ---: | ---: | ---: | ---: |
| `oscillation` | 7 | 71.4% | 0.0% | 0.0123 | 100.0% |
| `other_moving_fail` | 49 | 91.8% | 0.0% | 0.0132 | 100.0% |
| `success` | 108 | 83.3% | 0.0% | 0.0120 | 100.0% |
| `zero_movement` | 63 | 9.5% | 0.0% | 0.0027 | 100.0% |

## 4. Architectural Decision Summary

- **Best pre-execution failure AUROC:** `0.808`
- **Multimodal EE seed spread on `other_moving_fail`:** `0.0%`
- **Signal:** Failed modes appear unimodally collapsed or weakly separable in frozen PI0.5 → **prioritise Option 2 (Latent Connector / Soft-Prompt Fusion)** and use the P+L predictor as an auxiliary reward / curriculum signal.
