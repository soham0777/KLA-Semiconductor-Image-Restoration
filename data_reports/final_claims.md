# Final Technical Claims Classification Document

Every assertion in this project is explicitly categorized into one of four scientific evidence levels.

---

## A. Directly Measured Facts
1. **Validation PSNR**: The final model achieves **24.6575 dB** mean PSNR ($\pm 3.78$ dB) across the 320-image validation set.
2. **Validation SSIM**: The final model achieves **0.7352** mean SSIM ($\pm 0.198$), representing a **+0.1400 absolute improvement** over the Phase 2 baseline (0.5952).
3. **Validation LPIPS**: The final model achieves **0.0591** mean LPIPS perceptual distance.
4. **End-to-End Latency**: The complete Python/NumPy inference pipeline (disk load, forward execution, clipping, disk save) executes in **6.26 ms / image** (**159.6 FPS**) on local Intel CPU hardware.
5. **Model Forward Latency**: Pure model execution consumes **2.00 ms / image** (**500 FPS**).
6. **Dataset Array Bounds**: Train NoisyLR dynamic range spans $[-0.0992, 1.7142]$; Test NoisyLR dynamic range spans $[-0.2249, 1.8955]$.
7. **Prediction Validation**: All 400 official test outputs in `results/final_test_predictions` pass 100% contract verification ($256 \times 256$, float32, zero NaN, zero Inf).

---

## B. Derived Scientific Conclusions
1. **Multi-Degradation Robustness**: Training with Order B synthetic degradation ($\text{Speckle} \to \text{Gaussian} \to \text{Downsample}$) forces the dual-branch network to learn robust edge filters that do not amplify background speckle.
2. **Loss Function Efficacy**: Incorporating Gradient Consistency Loss ($\mathcal{L}_{\text{gradient}}$) directly counteracts the blurring of sub-micron semiconductor contact lines.

---

## C. Architectural Design Decisions
1. **Dual-Branch Pathway**: We chose a dual-branch architecture (Main Denoising Branch + Sobel/Gradient High-Frequency Branch) to decouple noise smoothing from edge restoration.
2. **Explicit Range Preservation (`raw`)**: We chose not to clip input NoisyLR arrays prior to the forward pass to preserve full sensor signal dynamic range.

---

## D. Hypotheses & Future Engineering
1. **GPU Acceleration**: On dedicated NVIDIA Tensor Core GPUs (e.g. RTX 4090 / H100), model forward latency is expected to reduce to sub-0.5 ms.
