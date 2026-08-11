# Bicubic Baseline Evaluation Report

## Validation Benchmark Summary
- **Validation Dataset Size**: 320 images
- **Interpolation Method**: Bicubic Interpolation ($2.0\times$ Spatial Upsampling)

| Metric | Mean | Std | Min | Max |
| :--- | :--- | :--- | :--- | :--- |
| **PSNR (dB)** | **22.8220** | 3.2513 | 10.1939 | 35.8634 |
| **SSIM** | **0.5276** | 0.2071 | 0.0918 | 0.9444 |
| **LPIPS** | **0.0812** | 0.0384 | 0.0123 | 0.4550 |

## Evaluation Notes
1. Bicubic interpolation performs spatial upsampling without explicit denoising, serving as the quantitative lower bound.
2. LPIPS computed using AlexNet backbone with single-channel grayscale replicated to 3 channels and scaled to $[-1, 1]$.
