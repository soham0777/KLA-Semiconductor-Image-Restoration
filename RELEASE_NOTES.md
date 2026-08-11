# Release v1.0.0 — Hackathon Submission Release

## SEMICON India Hackathon 2026 — KLA Challenge Official Release

### Key Features & Technical Highlights
- **Dual-Branch Detail Restoration Network**: Ultra-lightweight ($20.8\text{K}$ parameters) model combining a Main Denoising Branch with a High-Frequency Sobolev Edge Branch.
- **Structural Similarity Boost**: Achieves **0.7352 SSIM (+0.1400 absolute gain over Phase 2 baseline)** and **24.6575 dB PSNR** on the 320-sample validation split.
- **Fast Execution**: **2.00 ms / image** model forward latency (**6.26 ms / image** disk-to-disk throughput).
- **Official Test Set Validation**: Processed all 400 official test images with 100% output contract compliance ($256 \times 256$, single-channel `float32`, zero NaN, zero Inf).
- **Automated CI & Unit Testing**: Verified unit test suite passing 100% success (`python -m unittest discover tests`).
