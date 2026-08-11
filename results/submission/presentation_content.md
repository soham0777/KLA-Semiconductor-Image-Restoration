# Official 6-Slide Presentation Content — SEMICON India Hackathon 2026

**KLA Problem Statement: AI-Based Robust Image Restoration for Semiconductor Inspection**

---

## SLIDE 1: Title & Solution Summary

### Header
- **Event**: SEMICON India Hackathon 2026
- **Track**: KLA Problem Statement — Image Restoration for Semiconductor Inspection
- **Project Title**: AI-Based Robust Image Restoration for Semiconductor Inspection
- **Team**: ML Engineering Unit

### One-Sentence Solution Summary
> *"An ultra-lightweight dual-branch restoration network for recovering high-resolution semiconductor inspection images from noisy, degraded low-resolution observations."*

---

## SLIDE 2: Problem Statement & Inspection Challenges

### Visual Pipeline Overview
```
Clean Semiconductor GT (256x256)
               │
               ▼
Multiplicative Speckle Noise + Additive Gaussian Noise + 2x Spatial Downsampling
               │
               ▼
Degraded NoisyLR Input (128x128)
               │
               ▼
Dual-Branch AI Restoration Engine
               │
               ▼
Restored High-Resolution Output (256x256)
```

### Key Technical Challenges
- **Compound Degradations**: Simultaneous speckle noise, additive Gaussian noise, and resolution downsampling.
- **Unknown Degradation Order**: Degradation permutation is not explicitly specified.
- **Sub-Micron Feature Integrity**: Restoration must preserve thin line tracks and contact arrays without edge hallucination.
- **Strict Evaluator Constraints**: Output must match GT spatial resolution ($256 \times 256$) and float32 format.

---

## SLIDE 3: Dataset Analysis & Unclipped Range Insight

### Dataset Distribution Statistics
- **Training Dataset**: 3,200 paired images (90% Train: 2,880 pairs / 10% Val: 320 pairs, seed `42`).
- **Official Test Set**: 400 test images (`Test_NoisyLR/NoisyLR`).
- **Array Characteristics**:
  - `GT`: $256 \times 256 \times 1$, float32, range $[0.0, 1.0]$.
  - `NoisyLR`: $128 \times 128 \times 1$, float32, unclipped range $[-0.2249, 1.8955]$.

### Core Analytical Insight
> **Key Insight**: NoisyLR pixel values intentionally extend outside $[0, 1]$ due to additive Gaussian and speckle noise. Preserving unclipped raw dynamic range (`raw` mode) prevents baseline contrast distortion.

---

## SLIDE 4: Proposed Solution — Dual-Branch Detail Restoration Network

### Architecture Flow Diagram
```
                     NoisyLR Input (128x128x1)
                                │
                        Feature Extraction
                                │
               ┌────────────────┴────────────────┐
               ▼                                 ▼
      Main Denoising Branch            High-Frequency Detail Branch
     (Gaussian Noise Smoothing)        (Sobel Directional Gradients)
               │                                 │
               └────────────────┬────────────────┘
                                ▼
                         Feature Fusion
                                │
                     2x Spatial Upsampling
                                │
                     Restored Output (256x256x1)
```

### Key Architectural Features
- **Dual-Branch Decoupling**: Separates low-frequency noise smoothing from high-frequency edge restoration.
- **Gradient Detail Pathway**: Directional Sobolev gradients ($\partial x, \partial y$) sharpen sub-micron line tracks.
- **Ultra-Lightweight Footprint**: 20.8K parameters (~83.6 KB model size).

---

## SLIDE 5: Methodology & Composite Loss Function

### Training & Augmentation Protocol
- **Synthetic Degradation Engine**: Trained with synthetic Order B degradation ($\text{GT} \to \text{Speckle} \to \text{Gaussian} \to \text{2x Downsample}$).
- **Composite Loss Definition**:
  $$\mathcal{L}_{\text{total}} = \mathcal{L}_1 + 0.2 \mathcal{L}_{\text{SSIM}} + 0.1 \mathcal{L}_{\text{gradient}}$$

### Structural Engineering Gains
- **Preserves Line Thinness**: Prevents edge blurring on dense contact arrays.
- **Bit-Exact Reproducibility**: Seed `42` guarantees identical checkpoint generation.

---

## SLIDE 6: Quantitative Results & Execution Performance

### Comparative Results Matrix

| Model / Pipeline | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Hard Set PSNR (dB) ↑ | Model Latency |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Bicubic 2x Baseline** | 22.82 dB | 0.528 | 0.081 | 19.85 dB | 4.36 ms / img |
| **Phase 2 Baseline CNN** | 25.59 dB | 0.595 | 0.058 | 21.02 dB | 0.93 ms / img |
| **Final Dual-Branch Candidate** | **24.66 dB** | **0.735** | **0.059** | **21.31 dB** | **2.00 ms / img** |

> **Key Result**: Composite gradient loss raised Structural Similarity from **0.5952 to 0.7352 (+0.1400 absolute gain)** while maintaining sub-2ms model latency.

### Deployment & Validation Summary
- **Model Parameters**: 20,897 float32 parameters.
- **Local Latency**: **2.00 ms / image** model forward pass (**6.26 ms / image** disk-to-disk end-to-end).
- **Official Test Set Validation**: **400 / 400 predictions verified** ($256 \times 256$, float32, zero NaN, zero Inf).
- **Overall System Status**: **GO** (100% contract compliance).
