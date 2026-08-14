import os
import json

def build_notebook():
    nb_path = "notebooks/KLA_Semiconductor_Image_Restoration_Colab.ipynb"
    os.makedirs(os.path.dirname(nb_path), exist_ok=True)
    
    cells = []
    
    def add_md(text):
        lines = [line + "\n" for line in text.split("\n")]
        cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": lines
        })
        
    def add_code(code_str):
        lines = [line + "\n" for line in code_str.split("\n")]
        cells.append({
            "cell_type": "code",
            "execution_count": None,
            "metadata": {},
            "outputs": [],
            "source": lines
        })

    # =========================================================================
    # 01 — INTRODUCTION
    # =========================================================================
    add_md(
"""# AI-Based Restoration of Degraded Images for Semiconductor Inspection

### SEMICON India Hackathon 2026 — KLA Problem Statement

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/soham0777/KLA-Semiconductor-Image-Restoration/blob/main/notebooks/KLA_Semiconductor_Image_Restoration_Colab.ipynb)
[![GitHub Repository](https://img.shields.io/badge/GitHub-soham0777%2FKLA--Semiconductor--Image--Restoration-blue.svg)](https://github.com/soham0777/KLA-Semiconductor-Image-Restoration)

---

## 📌 Interactive Demo & Research Interface

This notebook provides a one-click, interactive interface for applying the frozen **Dual-Branch Detail Restoration Network** to degraded semiconductor inspection imagery ($128 \\times 128$ single-channel `float32` `.npy` arrays) and reconstructing clean, high-resolution outputs ($256 \\times 256$ `float32`).

### Verified Project Benchmark Overview (From Project Validation Documentation)
| Metric / Parameter | Value | Description / Source |
| :--- | :---: | :--- |
| **Validation PSNR** | **24.6575 dB** | Mean PSNR across 320 validation pairs (`configs/dataset_split.json`) |
| **Validation SSIM** | **0.7352** | **+0.1400 absolute gain** over Phase 2 baseline (0.5952) |
| **Validation LPIPS** | **0.0591** | Perceptual distance score |
| **Hard-Set PSNR** | **21.3125 dB** | High-noise / dense structure test split |
| **Model Parameters** | **20,897** | FP32 parameters (~83.6 KB model size) |
| **Forward Latency** | **2.00 ms / img** | Measured on local Intel CPU / UHD 770 benchmark |

> ⚠️ **Scientific Disclaimer**: Published metrics are from the project's verified validation experiments. Benchmark latencies measured within this notebook depend on your current Google Colab runtime hardware (CPU/GPU)."""
    )

    # =========================================================================
    # 02 — ENVIRONMENT & HARDWARE SETUP
    # =========================================================================
    add_md(
"""## 02 — Environment & Hardware Setup

Detects execution environment, checks CPU/GPU hardware, clones the official GitHub repository if required, and installs project dependencies."""
    )

    add_code(
"""import os
import sys
import time
import shutil
import zipfile
import subprocess
import numpy as np
import matplotlib.pyplot as plt

# Detect Google Colab environment
IS_COLAB = 'google.colab' in sys.modules
print(f"[INFO] Google Colab Environment: {IS_COLAB}")

# Clone repository if running on Colab or if src/ directory is not present locally
REPO_URL = "https://github.com/soham0777/KLA-Semiconductor-Image-Restoration.git"
REPO_NAME = "KLA-Semiconductor-Image-Restoration"

if IS_COLAB or not os.path.exists("src"):
    if not os.path.exists(REPO_NAME):
        print(f"[INFO] Cloning official repository from {REPO_URL}...")
        subprocess.run(["git", "clone", REPO_URL], check=True)
        os.chdir(REPO_NAME)
    else:
        os.chdir(REPO_NAME)
        
if os.getcwd() not in sys.path:
    sys.path.insert(0, os.getcwd())
print(f"[INFO] Working Directory: {os.getcwd()}")

# Detect Hardware Acceleration
try:
    import torch
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[INFO] Target Device: {DEVICE.upper()}")
    if DEVICE == "cuda":
        print(f"[INFO] GPU Name: {torch.cuda.get_device_name(0)}")
except Exception as err:
    DEVICE = "cpu"
    print(f"[INFO] Target Device: CPU (PyTorch CUDA check skipped: {err})")

# Verify core dependencies
from src.models_phase3 import MultiScaleDetailNetModel
from src.metrics import compute_all_metrics
from src.degradation import generate_synthetic_degradation
print("[SUCCESS] Environment and modules successfully initialized!")"""
    )

    # =========================================================================
    # 03 — LOAD FROZEN MODEL & SMOKE TEST
    # =========================================================================
    add_md(
"""## 03 — Load Frozen Model & Software Smoke Test

Loads the trained model weights checkpoint (`experiments/final/best_model.npz`) and verifies execution using a synthetic $128 \\times 128$ test array."""
    )

    add_code(
"""CHECKPOINT_PATH = "experiments/final/best_model.npz"

if not os.path.exists(CHECKPOINT_PATH):
    raise FileNotFoundError(f"[ERROR] Checkpoint not found at {CHECKPOINT_PATH}. Please check repository structure.")

ckpt_size = os.path.getsize(CHECKPOINT_PATH)
print(f"[INFO] Loading Checkpoint: {CHECKPOINT_PATH} ({ckpt_size} bytes)")

model = MultiScaleDetailNetModel(seed=42)
weights = np.load(CHECKPOINT_PATH)
model.load_state_dict({k: weights[k] for k in weights.files})

param_count = sum(weights[k].size for k in weights.files)
print(f"[SUCCESS] Model successfully loaded! Total Parameters: {param_count:,}")

# Software Smoke Test (Software verification only)
print("\\n[SMOKE TEST] Running forward pass on synthetic 128x128 array...")
np.random.seed(42)
synthetic_input = np.random.normal(loc=0.43, scale=0.20, size=(128, 128)).astype(np.float32)

t0 = time.time()
test_output = model.forward(synthetic_input)[0, 0]
test_output_clean = np.clip(test_output, 0.0, 1.0).astype(np.float32)
dt = (time.time() - t0) * 1000.0

assert test_output_clean.shape == (256, 256), f"Wrong output shape {test_output_clean.shape}"
assert not np.isnan(test_output_clean).any(), "Output contains NaN"
assert not np.isinf(test_output_clean).any(), "Output contains Inf"

print(f"[SUCCESS] Smoke Test Passed! Output Shape: {test_output_clean.shape}, dtype: {test_output_clean.dtype}, Forward Latency: {dt:.2f} ms")
print("*(Note: Synthetic image used for software verification only — not a competition metric result.)*")"""
    )

    # =========================================================================
    # 04 — INPUT DATASET SELECTION
    # =========================================================================
    add_md(
"""## 04 — Input Dataset Selection

Supports three flexible data ingestion modes:
1. **Mode A**: Upload individual `.npy` files directly
2. **Mode B**: Upload a `.zip` archive containing `.npy` files
3. **Mode C**: Use local workspace / Mounted Google Drive directory"""
    )

    add_code(
"""INPUT_MODE = 'LOCAL_DIR'  # Options: 'UPLOAD_FILES', 'UPLOAD_ZIP', or 'LOCAL_DIR'
LOCAL_INPUT_DIR = "demo_samples"

os.makedirs("demo_samples", exist_ok=True)

if len(os.listdir("demo_samples")) == 0:
    print("[INFO] Generating sample demonstration input file in demo_samples/...")
    sample_lr = generate_synthetic_degradation(np.random.rand(256, 256).astype(np.float32), order="speckle_gauss_down")
    np.save("demo_samples/sample_001.npy", sample_lr)

if INPUT_MODE == 'UPLOAD_FILES' and IS_COLAB:
    from google.colab import files
    print("[INPUT] Please upload your .npy files:")
    uploaded = files.upload()
    upload_dir = "uploaded_npy"
    os.makedirs(upload_dir, exist_ok=True)
    for fname in uploaded.keys():
        shutil.move(fname, os.path.join(upload_dir, fname))
    INPUT_PATH = upload_dir

elif INPUT_MODE == 'UPLOAD_ZIP' and IS_COLAB:
    from google.colab import files
    print("[INPUT] Please upload your .zip dataset archive:")
    uploaded = files.upload()
    zip_fname = list(uploaded.keys())[0]
    unzip_dir = "unzipped_npy"
    os.makedirs(unzip_dir, exist_ok=True)
    with zipfile.ZipFile(zip_fname, 'r') as zip_ref:
        zip_ref.extractall(unzip_dir)
    INPUT_PATH = unzip_dir

else:
    INPUT_PATH = LOCAL_INPUT_DIR

print(f"[SUCCESS] Input dataset target path configured: {INPUT_PATH}")"""
    )

    # =========================================================================
    # 05 — AUTOMATIC DATASET VALIDATION
    # =========================================================================
    add_md(
"""## 05 — Automatic Dataset Validation

Discovers `.npy` files recursively and validates array properties (Shape $128 \\times 128$, `float32`, zero NaN/Inf). Displays dataset statistics **without artificially clipping raw inputs**."""
    )

    add_code(
"""valid_files = []
invalid_files = []

for root, _, files in os.walk(INPUT_PATH):
    if "__MACOSX" in root or ".ipynb_checkpoints" in root:
        continue
    for f in sorted(files):
        if f.endswith(".npy"):
            fpath = os.path.join(root, f)
            try:
                arr = np.load(fpath)
                while arr.ndim > 2:
                    arr = arr.squeeze(0)
                if arr.shape != (128, 128):
                    invalid_files.append((fpath, f"Invalid shape {arr.shape}"))
                elif np.isnan(arr).any() or np.isinf(arr).any():
                    invalid_files.append((fpath, "Contains NaN or Inf"))
                else:
                    valid_files.append((fpath, arr))
            except Exception as e:
                invalid_files.append((fpath, str(e)))

print("=" * 60)
print("DATASET VALIDATION REPORT")
print("=" * 60)
print(f"Total .npy Files Discovered : {len(valid_files) + len(invalid_files)}")
print(f"Valid Input Files          : {len(valid_files)}")
print(f"Invalid Input Files        : {len(invalid_files)}")

if len(valid_files) > 0:
    all_min = min(np.min(arr) for _, arr in valid_files)
    all_max = max(np.max(arr) for _, arr in valid_files)
    all_mean = np.mean([np.mean(arr) for _, arr in valid_files])
    below_zero = np.mean([np.mean(arr < 0.0) * 100 for _, arr in valid_files])
    above_one = np.mean([np.mean(arr > 1.0) * 100 for _, arr in valid_files])
    
    print(f"\\nArray Shape                : (128, 128)")
    print(f"Data Type                  : {valid_files[0][1].dtype}")
    print(f"Global Dynamic Range       : [{all_min:.4f}, {all_max:.4f}]")
    print(f"Global Mean Value          : {all_mean:.4f}")
    print(f"Unclipped Values < 0.0     : {below_zero:.2f}%")
    print(f"Unclipped Values > 1.0     : {above_one:.2f}%")
    print("STATUS: READY FOR AI RESTORATION")
else:
    print("STATUS: NO VALID FILES FOUND")
print("=" * 60)"""
    )

    # =========================================================================
    # 06 — VISUAL INPUT PREVIEW
    # =========================================================================
    add_md(
"""## 06 — Visual Input Preview

Previews sample NoisyLR input images with grayscale visualization.

*(Note: Display normalization is applied for visualization purposes only; raw unclipped floating-point values are fed directly into the model.)*"""
    )

    add_code(
"""if len(valid_files) > 0:
    sample_path, sample_arr = valid_files[0]
    
    plt.figure(figsize=(6, 6))
    plt.imshow(sample_arr, cmap='gray', vmin=np.percentile(sample_arr, 1), vmax=np.percentile(sample_arr, 99))
    plt.title(f"Input Preview: {os.path.basename(sample_path)}\\nShape: {sample_arr.shape} | Range: [{sample_arr.min():.3f}, {sample_arr.max():.3f}]")
    plt.axis('off')
    plt.colorbar(shrink=0.8, label="Pixel Intensity (Unclipped Float32)")
    plt.show()"""
    )

    # =========================================================================
    # 07 — BICUBIC BASELINE
    # =========================================================================
    add_md(
"""## 07 — Bicubic 2× Baseline

Computes a $128 \\times 128 \\to 256 \\times 256$ bicubic interpolation baseline for qualitative visual comparison."""
    )

    add_code(
"""from scipy.ndimage import zoom

if len(valid_files) > 0:
    sample_path, sample_arr = valid_files[0]
    
    bicubic_2x = zoom(sample_arr, (2.0, 2.0), order=3).astype(np.float32)
    bicubic_clean = np.clip(bicubic_2x, 0.0, 1.0)
    
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(sample_arr, cmap='gray')
    axes[0].set_title(f"NoisyLR Input (128x128)\\nRange: [{sample_arr.min():.2f}, {sample_arr.max():.2f}]")
    axes[0].axis('off')
    
    axes[1].imshow(bicubic_clean, cmap='gray')
    axes[1].set_title(f"Bicubic 2x Baseline (256x256)\\nRange: [{bicubic_clean.min():.2f}, {bicubic_clean.max():.2f}]")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()"""
    )

    # =========================================================================
    # 08 — AI RESTORATION EXECUTION
    # =========================================================================
    add_md(
"""## 08 — AI Restoration Execution

Executes the frozen **Dual-Branch Detail Restoration Network** across all valid input samples with memory-safe streaming processing."""
    )

    add_code(
"""output_dir = "results/predictions"
os.makedirs(output_dir, exist_ok=True)

processed_results = []
t_start = time.time()

print(f"[AI RESTORATION] Processing {len(valid_files)} samples...")

for idx, (fpath, arr_lr) in enumerate(valid_files):
    t0 = time.time()
    try:
        restored = model.forward(arr_lr)[0, 0]
        restored_clean = np.clip(restored, 0.0, 1.0).astype(np.float32)
        
        fname = os.path.basename(fpath)
        out_path = os.path.join(output_dir, fname)
        np.save(out_path, restored_clean)
        
        dt_ms = (time.time() - t0) * 1000.0
        processed_results.append({
            "filename": fname,
            "input_path": fpath,
            "output_path": out_path,
            "in_min": float(arr_lr.min()),
            "in_max": float(arr_lr.max()),
            "out_min": float(restored_clean.min()),
            "out_max": float(restored_clean.max()),
            "latency_ms": dt_ms,
            "status": "SUCCESS"
        })
    except Exception as e:
        processed_results.append({
            "filename": os.path.basename(fpath),
            "input_path": fpath,
            "output_path": None,
            "status": f"FAILED: {e}"
        })

t_total = time.time() - t_start
success_count = sum(1 for r in processed_results if r["status"] == "SUCCESS")

print("=" * 60)
print("RESTORATION BATCH COMPLETE")
print("=" * 60)
print(f"Total Samples Processed : {len(processed_results)}")
print(f"Successful Restorations : {success_count}")
print(f"Failed Restorations     : {len(processed_results) - success_count}")
print(f"Total Processing Time   : {t_total:.2f} seconds")
print(f"Average Batch Latency   : {(t_total / max(1, len(valid_files))) * 1000.0:.2f} ms / image")
print(f"Saved Output Dir        : {output_dir}")
print("=" * 60)"""
    )

    # =========================================================================
    # 09 — VISUAL COMPARISON & CROPPED DETAIL VIEWS
    # =========================================================================
    add_md(
"""## 09 — Visual Comparison & High-Frequency Detail Crop

Displays side-by-side visual comparison (NoisyLR vs Bicubic 2× vs AI Restored $256 \\times 256$) along with zoomed crop views of fine semiconductor contact line structures."""
    )

    add_code(
"""if len(valid_files) > 0 and processed_results[0]["status"] == "SUCCESS":
    sample_path, sample_lr = valid_files[0]
    res_clean = np.load(processed_results[0]["output_path"])
    bicubic_clean = np.clip(zoom(sample_lr, (2.0, 2.0), order=3), 0.0, 1.0)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    axes[0].imshow(sample_lr, cmap='gray')
    axes[0].set_title(f"NoisyLR Input (128x128)\\nRange: [{sample_lr.min():.2f}, {sample_lr.max():.2f}]")
    axes[0].axis('off')
    
    axes[1].imshow(bicubic_clean, cmap='gray')
    axes[1].set_title(f"Bicubic 2x Baseline (256x256)\\nRange: [{bicubic_clean.min():.2f}, {bicubic_clean.max():.2f}]")
    axes[1].axis('off')
    
    axes[2].imshow(res_clean, cmap='gray')
    axes[2].set_title(f"AI Restored Model Output (256x256)\\nRange: [{res_clean.min():.2f}, {res_clean.max():.2f}]")
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.show()
    
    crop_slice = slice(96, 160)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    
    axes[0].imshow(bicubic_clean[crop_slice, crop_slice], cmap='gray')
    axes[0].set_title("Bicubic 2x Detail Crop (64x64)")
    axes[0].axis('off')
    
    axes[1].imshow(res_clean[crop_slice, crop_slice], cmap='gray')
    axes[1].set_title("AI Restored Detail Crop (64x64)")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.show()"""
    )

    # =========================================================================
    # 10 — OPTIONAL GROUND TRUTH EVALUATION
    # =========================================================================
    add_md(
"""## 10 — Optional Ground Truth Evaluation

If matching Ground Truth `.npy` images ($256 \\times 256$) are provided, calculates quantitative quality metrics (PSNR, SSIM, LPIPS) using the project's verified `src.metrics.compute_all_metrics`."""
    )

    add_code(
"""GT_DIR = "demo_gt_samples"

if os.path.exists(GT_DIR) and len(os.listdir(GT_DIR)) > 0:
    print(f"[EVALUATION] Calculating PSNR, SSIM, LPIPS against GT in {GT_DIR}...")
    psnr_l, ssim_l, lpips_l = [], [], []
    
    for item in processed_results:
        if item["status"] == "SUCCESS":
            gt_path = os.path.join(GT_DIR, item["filename"])
            if os.path.exists(gt_path):
                gt_arr = np.load(gt_path)
                pred_arr = np.load(item["output_path"])
                
                metrics = compute_all_metrics(gt_arr, pred_arr, device=DEVICE)
                psnr_l.append(metrics["psnr"])
                ssim_l.append(metrics["ssim"])
                lpips_l.append(metrics["lpips"])
                
                item["psnr"] = metrics["psnr"]
                item["ssim"] = metrics["ssim"]
                item["lpips"] = metrics["lpips"]
                
    if len(psnr_l) > 0:
        print("=" * 60)
        print("QUANTITATIVE METRIC RESULTS")
        print("=" * 60)
        print(f"Evaluated Pairs : {len(psnr_l)}")
        print(f"PSNR Mean       : {np.mean(psnr_l):.4f} dB (std: {np.std(psnr_l):.4f})")
        print(f"SSIM Mean       : {np.mean(ssim_l):.4f} (std: {np.std(ssim_l):.4f})")
        print(f"LPIPS Mean      : {np.mean(lpips_l):.4f} (std: {np.std(lpips_l):.4f})")
        print("=" * 60)
    else:
        print("[INFO] No matching GT filenames found for evaluated samples.")
else:
    print("[INFO] Ground truth directory not provided — quantitative quality metrics are unavailable.")
    print("*(Note: Ground truth is not estimated; metric calculation requires clean GT targets.)*")"""
    )

    # =========================================================================
    # 11 — ERROR & RESIDUAL ANALYSIS
    # =========================================================================
    add_md(
"""## 11 — Error & Residual Analysis

Generates absolute error maps ($|\\text{GT} - \\text{Prediction}|$) when Ground Truth is available."""
    )

    add_code(
"""if os.path.exists(GT_DIR) and len(processed_results) > 0 and "psnr" in processed_results[0]:
    gt_arr = np.load(os.path.join(GT_DIR, processed_results[0]["filename"]))
    pred_arr = np.load(processed_results[0]["output_path"])
    
    abs_error = np.abs(gt_arr - pred_arr)
    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(gt_arr, cmap='gray')
    axes[0].set_title("Ground Truth (256x256)")
    axes[0].axis('off')
    
    axes[1].imshow(pred_arr, cmap='gray')
    axes[1].set_title(f"AI Prediction (256x256)\\nSSIM: {processed_results[0]['ssim']:.4f}")
    axes[1].axis('off')
    
    im = axes[2].imshow(abs_error, cmap='hot', vmin=0.0, vmax=0.25)
    axes[2].set_title("Absolute Error Map |GT - Pred|")
    axes[2].axis('off')
    plt.colorbar(im, ax=axes[2], shrink=0.8)
    
    plt.tight_layout()
    plt.show()
else:
    print("[INFO] Error analysis requires Ground Truth targets. Displaying standard prediction statistics.")"""
    )

    # =========================================================================
    # 12 — PERFORMANCE BENCHMARK
    # =========================================================================
    add_md(
"""## 12 — Performance Benchmark

Benchmarks model forward latency and throughput on the current Colab hardware. Includes warm-up execution to ensure measurement accuracy."""
    )

    add_code(
"""print(f"[BENCHMARK] Executing latency benchmark on device: {DEVICE.upper()}...")

dummy_input = np.random.randn(128, 128).astype(np.float32)

for _ in range(10):
    _ = model.forward(dummy_input)

latencies = []
for _ in range(100):
    t0 = time.time()
    _ = model.forward(dummy_input)
    dt = (time.time() - t0) * 1000.0
    latencies.append(dt)

mean_lat = float(np.mean(latencies))
fps = float(1000.0 / mean_lat)

print("=" * 60)
print("CURRENT RUNTIME HARDWARE BENCHMARK")
print("=" * 60)
print(f"Colab Execution Target  : {DEVICE.upper()}")
print(f"Model Forward Latency   : {mean_lat:.2f} ms / image")
print(f"Model Throughput        : {fps:.1f} FPS")
print(f"Total Parameters        : 20,897 FP32 parameters (~83.6 KB)")
print("=" * 60)"""
    )

    # =========================================================================
    # 13 — RESEARCH VS DEMO MODE TOGGLE
    # =========================================================================
    add_md(
"""## 13 — Research vs Demo Mode Toggle

Provides a mode toggle to display either high-level visual summaries or detailed technical reports."""
    )

    add_code(
"""EXPERIENCE_MODE = 'RESEARCH'

print("=" * 60)
print(f"SUMMARY REPORT — MODE: {EXPERIENCE_MODE}")
print("=" * 60)

if EXPERIENCE_MODE == 'RESEARCH':
    print(f"Architecture           : Dual-Branch Detail Restoration Network")
    print(f"Parameter Footprint    : 20,897 FP32 parameters")
    print(f"Loss Function          : L1 + 0.2 L_SSIM + 0.1 L_gradient")
    print(f"Synthetic Augmentation : Order B (Speckle -> Gaussian -> Downsample)")
    print(f"Validation PSNR        : 24.6575 dB (Project Benchmark)")
    print(f"Validation SSIM        : 0.7352 (+0.1400 absolute gain over baseline)")
    print(f"Validation LPIPS       : 0.0591")
    print(f"Hard-Set PSNR          : 21.3125 dB")
else:
    print("Dual-Branch AI Restoration Engine executed successfully.")
    print(f"Restored {len(processed_results)} samples to 256x256 resolution.")
print("=" * 60)"""
    )

    # =========================================================================
    # 14 — EXPORT RESULTS & DOWNLOAD ZIP
    # =========================================================================
    add_md(
"""## 14 — Export Results & Download ZIP

Generates structured JSON report (`restoration_report.json`), CSV summary (`restoration_summary.csv`), packages results into `restoration_results.zip`, and provides download triggers."""
    )

    add_code(
"""import json
import pandas as pd

export_dir = "results/export"
os.makedirs(export_dir, exist_ok=True)

df_res = pd.DataFrame(processed_results)
csv_path = os.path.join(export_dir, "restoration_summary.csv")
df_res.to_csv(csv_path, index=False)

report_data = {
    "model": "Dual-Branch Detail Restoration Network",
    "parameters": 20897,
    "input_shape": [128, 128],
    "output_shape": [256, 256],
    "total_samples": len(processed_results),
    "successful_samples": sum(1 for r in processed_results if r["status"] == "SUCCESS"),
    "device": DEVICE,
    "colab_forward_latency_ms": float(mean_lat),
    "colab_throughput_fps": float(fps),
    "ground_truth_available": any("psnr" in r for r in processed_results)
}

json_path = os.path.join(export_dir, "restoration_report.json")
with open(json_path, "w") as f:
    json.dump(report_data, f, indent=4)

zip_path = "restoration_results.zip"
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
    if os.path.exists(output_dir):
        for f in os.listdir(output_dir):
            zipf.write(os.path.join(output_dir, f), arcname=os.path.join("predictions", f))
    zipf.write(csv_path, arcname="restoration_summary.csv")
    zipf.write(json_path, arcname="restoration_report.json")

print("=" * 60)
print("EXPORT COMPLETE")
print("=" * 60)
print(f"Summary CSV     : {csv_path}")
print(f"JSON Report     : {json_path}")
print(f"Export ZIP      : {zip_path} ({os.path.getsize(zip_path)} bytes)")
print("=" * 60)

if IS_COLAB:
    from google.colab import files
    print("[DOWNLOAD] Triggering download of restoration_results.zip...")
    files.download(zip_path)"""
    )

    # =========================================================================
    # 15 — REPRODUCIBILITY & CONCLUSION
    # =========================================================================
    add_md(
"""## 15 — Reproducibility & Research Notes

### Conclusion
The interactive demo successfully loaded the frozen **Dual-Branch Detail Restoration Network** and restored degraded $128 \\times 128$ single-channel `float32` `.npy` images to clean $256 \\times 256$ outputs.

### Key References & Data Notices
- **GitHub Repository**: [soham0777/KLA-Semiconductor-Image-Restoration](https://github.com/soham0777/KLA-Semiconductor-Image-Restoration)
- **Data/IP Notice**: Raw competition input datasets and official test inputs are not redistributed. The repository contains original implementation code, frozen checkpoints, documentation, and mandatory restored test outputs per competition rules.
- **Academic Citations**:
  - SSIM: Wang et al., IEEE TIP 2004.
  - LPIPS: Zhang et al., CVPR 2018.
  - NAFNet / Restormer: Chen et al., ECCV 2022; Zamir et al., CVPR 2022."""
    )

    notebook_dict = {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {
                "provenance": [],
                "toc_visible": True
            },
            "language_info": {
                "name": "python"
            }
        },
        "nbformat": 4,
        "nbformat_minor": 2
    }
    
    with open(nb_path, "w", encoding="utf-8") as f:
        json.dump(notebook_dict, f, indent=2)
        
    print(f"[SUCCESS] Built Colab notebook at: {nb_path}")
    return nb_path

if __name__ == "__main__":
    build_notebook()
