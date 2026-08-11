# Metric Validation Report

## Metric Implementations Audit (`src/metrics.py`)

### 1. PSNR (Peak Signal-to-Noise Ratio)
- **Formula**: $\text{PSNR} = 10 \cdot \log_{10} \left( \frac{\text{MAX}_I^2}{\text{MSE}} \right)$
- **Data Range**: Strictly set to `data_range = 1.0` (matching GT array normalization $[0, 1]$).
- **Implementation**: Uses `skimage.metrics.peak_signal_noise_ratio`.
- **Validation Unit Test**: Identical images return $\infty$ dB; noise offset $\epsilon = 0.05$ returns $26.02$ dB (exact analytical match).

### 2. SSIM (Structural Similarity Index Measure)
- **Data Range**: Set to `data_range = 1.0`.
- **Spatial Dimensions**: Evaluated on full $256 \times 256$ restored single-channel array.
- **Implementation**: Uses `skimage.metrics.structural_similarity(gt, pred, data_range=1.0)`.

### 3. LPIPS (Learned Perceptual Image Patch Similarity)
- **Input Channels**: Single-channel grayscale $[0, 1]$ arrays are replicated 3x to form $(1, 3, 256, 256)$ tensors scaled to $[-1, 1]$ solely for the feature backbone.
- **Data Safety**: Single-channel restored predictions are NOT modified or converted to 3-channel format outside the LPIPS calculation.
