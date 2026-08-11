# Verified Presentation Claims Audit Document

Every numerical statement in `results/submission/presentation_content.md` has been verified against `results/submission/final_results_verified.csv`.

---

## Verified Numerical Claims
1. **Validation PSNR**: 24.6575 dB (Reported as 24.66 dB on Slide 6).
2. **Validation SSIM**: 0.7352 (Reported as 0.735 on Slide 6, representing **+0.1400 absolute improvement** over Phase 2 baseline 0.5952).
3. **Validation LPIPS**: 0.0591 (Reported as 0.059 on Slide 6).
4. **Hard Validation Set PSNR**: 21.3125 dB (Reported as 21.31 dB on Slide 6).
5. **Parameter Count**: 20,897 float32 parameters (Reported as 20.8K on Slide 4 & 6).
6. **Model Latency**: 2.00 ms / image (Measured on local Intel CPU / UHD 770, reported on Slide 6).
7. **End-to-End Latency**: 6.26 ms / image disk-to-disk (Reported on Slide 6).
8. **Official Test Set**: 400 / 400 predictions verified ($256 \times 256$, float32, zero NaN, zero Inf, reported on Slide 6).

---

## Disclaimers & Language Precision
- Hardware latency is explicitly stated as measured on local CPU/Intel UHD 770 hardware.
- No claims are made regarding hidden test set scores or fabricated H100 benchmarks.
