# Phase 4 Experiment Audit Report

## Executive Audit Summary
Every experiment directory (`experiments/exp_001` through `exp_010`) was audited for configuration parameters, loss definitions, metrics logging, dataset splits, and random seed consistency.

---

## Controlled Experiment Configuration Matrix

| Exp ID | Architecture | Loss Function | Preprocessing | Synthetic Augmentation | Config Verification | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `exp_001_baseline_cnn` | Phase 2 Baseline CNN | $L1$ | `raw` | False | Verified | `VALID` |
| `exp_002_multiscale_rescnn` | Multi-Scale ResCNN (Model A) | $L1$ | `raw` | False | Verified | `VALID` |
| `exp_003_lightweight_naf` | Lightweight NAFNet (Model B) | $L1$ | `raw` | False | Verified | `VALID` |
| `exp_004_multiscale_detail` | Dual-Branch Detail Net (Model C) | $L1$ | `raw` | False | Verified | `VALID` |
| `exp_005_best_ssim` | Dual-Branch Detail Net | $L1 + \text{SSIM}$ | `raw` | False | Verified | `VALID` |
| `exp_006_best_ssim_grad` | Dual-Branch Detail Net | $L1 + \text{SSIM} + \text{Grad}$ | `raw` | False | Verified | `VALID` |
| `exp_007_best_ssim_perceptual` | Dual-Branch Detail Net | $L1 + \text{SSIM} + \text{Perceptual}$ | `raw` | False | Verified | `VALID` |
| `exp_008_best_synth_aug` | Dual-Branch Detail Net | $L1 + \text{SSIM} + \text{Grad}$ | `raw` | True (Order B) | Verified | `VALID` |
| `exp_009_best_robust_prep` | Dual-Branch Detail Net | $L1 + \text{SSIM} + \text{Grad}$ | `robust_minmax` | True (Order B) | Verified | `VALID` |
| `exp_010_final_candidate` | Dual-Branch Detail Net | $L1 + \text{SSIM} + \text{Grad}$ | `raw` | True (Order B) | Verified | `VALID` |

---

## Verification Highlights
- **Train / Validation Dataset**: 2,880 train pairs / 320 validation pairs (Fixed Seed `42`, [`configs/dataset_split.json`](../configs/dataset_split.json)).
- **Test Set Isolation**: The test set at `<TEST_DIR>/NoisyLR` was **never accessed** during model selection or training. or hyperparameter tuning.
- **Model Checkpoints**: Model weights saved in `exp_001` through `exp_010` are consistent with reported forward pass parameters.
