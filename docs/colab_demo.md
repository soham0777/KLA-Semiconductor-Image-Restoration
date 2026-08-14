# Google Colab Interactive Demo Interface Documentation

## SEMICON India Hackathon 2026 — KLA Challenge Official Interactive Demo

---

## 1. Overview & Purpose

The **Google Colab Interactive Demo Notebook** ([`notebooks/KLA_Semiconductor_Image_Restoration_Colab.ipynb`](../notebooks/KLA_Semiconductor_Image_Restoration_Colab.ipynb)) provides a one-click, interactive research and demonstration interface for the finalized **Dual-Branch Detail Restoration Network**.

It enables researchers, competition judges, and engineers to evaluate the frozen model on custom or uploaded semiconductor inspection imagery without needing to configure local Python environments.

---

## 2. Technical Specifications

### Input Contract
- **Format**: Single-channel 2D NumPy array (`.npy`)
- **Spatial Resolution**: $128 \times 128$ pixels
- **Data Type**: `float32`
- **Dynamic Range**: Unclipped raw sensor values (supports negative values and peaks $> 1.0$)
- **Validation Rules**: Must contain 0 `NaN` values and 0 `Inf` values.

### Output Contract
- **Format**: Single-channel 2D NumPy array (`.npy`)
- **Spatial Resolution**: $256 \times 256$ pixels ($2\times$ spatial reconstruction)
- **Data Type**: `float32`
- **Dynamic Range**: Clipped to valid normalized GT intensity range $[0.0, 1.0]$
- **Guarantee**: Zero `NaN`, zero `Inf`, identical filename matching input.

---

## 3. Key Notebook Features & Workflow

1. **Environment Setup**: Detects Colab runtime environment, checks PyTorch CUDA GPU availability, and clones the official GitHub repository.
2. **Frozen Model Checkpoint**: Loads `experiments/final/best_model.npz` ($20,897$ parameters, ~83.6 KB model footprint) and runs a software smoke test.
3. **Flexible Ingestion**:
   - Mode A: Direct `.npy` file upload
   - Mode B: `.zip` archive upload with automatic extraction
   - Mode C: Local workspace or Mounted Google Drive directory
4. **Dataset Validation**: Computes global dynamic range, mean value, and unclipped percentages without altering raw input arrays.
5. **Visual Comparison**: Side-by-side display of NoisyLR ($128 \times 128$), Bicubic $2\times$ baseline ($256 \times 256$), and AI Restored output ($256 \times 256$), along with zoomed $64 \times 64$ crop views of sub-micron contact line structures.
6. **Optional Ground Truth Evaluation**: Computes PSNR, SSIM, and LPIPS metrics using `src.metrics.compute_all_metrics` if matching GT files are present.
7. **Hardware Latency Benchmark**: Performs warm-up runs and measures model forward latency and throughput FPS on the current Colab hardware.
8. **Export & Packaging**: Generates `restoration_summary.csv`, `restoration_report.json`, and packages all outputs into a downloadable `restoration_results.zip`.

---

## 4. Scientific Integrity & IP Safety Disclaimers

- **Frozen Model Integrity**: The notebook uses the frozen checkpoint `experiments/final/best_model.npz`. No architecture redesign, weight modification, or re-training occurs.
- **Metric Context**: Published validation metrics ($24.6575\text{ dB}$ PSNR, $0.7352$ SSIM, $0.0591$ LPIPS) are from the project's verified 320-sample validation split (`configs/dataset_split.json`). Hardware latencies measured within Colab depend on the runtime CPU/GPU allocated by Google Colab.
- **Dataset Non-Redistribution**: Raw competition training datasets ($3,200$ images) and official test inputs ($400$ images) are not embedded in the notebook or repository.
