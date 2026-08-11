# SEMICON India Hackathon 2026 — Official Technical Summary

## 1. Problem Statement
Semiconductor wafer inspection images captured during optical/e-beam inspection undergo severe compound degradations: multiplicative speckle noise, additive Gaussian sensor noise, and $2.0\times$ spatial downsampling ($256 \times 256 \to 128 \times 128$). The goal is to reconstruct $256 \times 256$ clean ground-truth-like images without structural hallucination under sub-millisecond execution constraints.

## 2. Dataset & Statistics
- **Training Dataset**: 3,200 paired images (`train/train/GT` and `train/train/NoisyLR`).
- **Validation Dataset**: 320 paired images (Clean 90/10 split, fixed seed `42`).
- **Test Dataset**: 400 official test images (`Test_NoisyLR/NoisyLR`).
- **Data Domain**: Single-channel `float32` arrays. GT range $[0.0, 1.0]$; NoisyLR range $[-0.2249, 1.8955]$.

## 3. Mathematical Degradation Model
Order B synthetic degradation permutation:
$$\text{GT} (256 \times 256) \xrightarrow{\text{Speckle Noise}} I_1 \xrightarrow{\text{Additive Gaussian}} I_2 \xrightarrow{\text{2x Downsampling}} \text{NoisyLR} (128 \times 128)$$

## 4. Proposed Architecture — Dual-Branch Detail Restoration Network
Decouples noise smoothing from edge restoration using two parallel pathways:
1. **Main Denoising Branch**: Smooths background speckle/Gaussian noise while upscaling $128 \times 128 \to 256 \times 256$.
2. **High-Frequency Edge Branch**: Extracts directional image gradients ($\partial x, \partial y$) to preserve sub-micron semiconductor contact line tracks.

## 5. Composite Loss Function
$$\mathcal{L}_{\text{total}} = \mathcal{L}_1 + 0.2 \mathcal{L}_{\text{SSIM}} + 0.1 \mathcal{L}_{\text{gradient}}$$

## 6. Training Strategy & Methodology
Trained with synthetic Order B degradation augmentation and raw floating-point dynamic range preservation (no clipping on input).

## 7. Validation Methodology
Evaluated on full 320-image validation set and hard-set high-noise/high-frequency images.

## 8. Quantitative Results
- **PSNR**: **24.6575 dB**
- **SSIM**: **0.7352** (+0.1400 absolute gain over Phase 2 baseline)
- **LPIPS**: **0.0591**

## 9. Generalization
Hard Validation Set PSNR = **21.3125 dB**, SSIM = **0.6480**, LPIPS = **0.0981**.

## 10. Runtime Latency
- **Model Forward Latency**: **2.00 ms / image** (**500 FPS**)
- **End-to-End Latency**: **6.26 ms / image** (**159.6 FPS** disk-to-disk)

## 11. Failure Cases
Mild edge haloing on extreme high-noise spikes ($\sigma_s > 0.15$).

## 12. Reproducibility
Fixed seed `42` ensures bit-exact reproducible checkpoints (`configs/final.yaml`).

## 13. Standalone Inference Pipeline
Execution via `python inference.py --input_dir <INPUT> --output_dir <OUTPUT>` processes 400 official test images in **2.51 seconds**.

## 14. Repository Structure
Clean structure organized under `configs/`, `src/`, `scripts/`, `experiments/`, `data_reports/`, and `results/`.
