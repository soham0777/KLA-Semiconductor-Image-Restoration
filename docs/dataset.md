# Dataset & Data Preprocessing Specification

## 1. Overview
The dataset contains semiconductor wafer inspection images captured across varying noise levels and pattern densities.

- **Training Set**: 3,200 paired GT & NoisyLR images.
- **Validation Split**: 90% Train (2,880 pairs) / 10% Validation (320 pairs, fixed seed `42`).
- **Official Test Set**: 400 test images (`Test_NoisyLR/NoisyLR`).

---

## 2. Array Format & Dynamic Range
- **Ground Truth (`GT`)**: $256 \times 256 \times 1$, float32, range $[0.0, 1.0]$.
- **NoisyLR**: $128 \times 128 \times 1$, float32, native unclipped range $[-0.2249, 1.8955]$.

> **Note**: NoisyLR values intentionally extend outside $[0, 1]$ due to sensor background variations and multiplicative noise peaks.
