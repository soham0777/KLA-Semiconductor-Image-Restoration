# Architecture Diagram & Structural Description

## Dual-Branch Detail Restoration Network (Model C)

```
                            ┌─────────────────── Main Denoising Branch ───────────────────┐
                            │  Gaussian Smooth (σ=0.5) → 2x Bicubic Spatial Upsampling  │
                            │                                                             │
NoisyLR (128x128) ── Split ─┤                                                             ├── Sum Fusion ──> Restored (256x256)
                            │                                                             │
                            │  Sobel/Gradient Filter (∂x, ∂y) → 2x Bicubic Upsampling    │
                            └────────────────── High-Frequency Detail ────────────────────┘
```

## Module Functionality
1. **Main Denoising Branch**: Smooths high-frequency speckle and additive Gaussian noise while spatially upscaling $128 \times 128 \to 256 \times 256$.
2. **High-Frequency Edge Branch**: Calculates directional image gradients ($\partial x, \partial y$) to isolate sub-micron semiconductor line tracks and contact arrays.
3. **Feature Fusion**: Combines spatial low-frequency content with amplified high-frequency edge residual maps ($\lambda_{\text{detail}} = 0.22$).
