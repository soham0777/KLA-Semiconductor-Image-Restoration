import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import zoom

# Add src to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.metrics import compute_all_metrics

def parse_args():
    parser = argparse.ArgumentParser(description="Bicubic Baseline Evaluation for KLA Challenge")
    parser.add_argument("--train-dir", type=str, default="data/train", help="Path to train dir")
    parser.add_argument("--split-json", type=str, default=r"configs/dataset_split.json", help="Path to split json")
    parser.add_argument("--output-dir", type=str, default=r"results/baseline_bicubic", help="Output directory")
    return parser.parse_args()

def upsample_bicubic(arr, target_shape=(256, 256)):
    zoom_factors = (target_shape[0] / arr.shape[0], target_shape[1] / arr.shape[1])
    return zoom(arr, zoom_factors, order=3)

def run_bicubic_baseline():
    args = parse_args()
    
    with open(args.split_json, "r", encoding="utf-8") as f:
        split_data = json.load(f)
        
    val_files = split_data["val_files"]
    gt_dir = Path(args.train_dir) / "GT" if (Path(args.train_dir) / "GT").exists() else Path(args.train_dir)
    lr_dir = Path(args.train_dir) / "NoisyLR" if (Path(args.train_dir) / "NoisyLR").exists() else Path(args.train_dir)
    
    output_dir = Path(args.output_dir)
    examples_dir = output_dir / "examples"
    os.makedirs(examples_dir, exist_ok=True)
    
    print(f"Evaluating Bicubic Baseline on {len(val_files)} validation pairs...")
    
    results = []
    
    for idx, fname in enumerate(val_files):
        gt_path = gt_dir / fname
        lr_path = lr_dir / fname
        
        gt_arr = np.load(gt_path)
        lr_arr = np.load(lr_path)
        
        # Bicubic upsample 128x128 -> 256x256
        lr_bicubic = upsample_bicubic(lr_arr, target_shape=gt_arr.shape)
        
        metrics = compute_all_metrics(gt_arr, lr_bicubic)
        metrics["filename"] = fname
        results.append(metrics)
        
        if (idx + 1) % 50 == 0 or (idx + 1) == len(val_files):
            print(f"Processed {idx+1}/{len(val_files)}: PSNR={metrics['psnr']:.2f} dB, SSIM={metrics['ssim']:.4f}, LPIPS={metrics['lpips']:.4f}")
            
        # Save sample visual outputs for first 5 val images
        if idx < 5:
            fig, axes = plt.subplots(1, 3, figsize=(12, 4))
            axes[0].imshow(gt_arr, cmap='gray', vmin=0, vmax=1)
            axes[0].set_title("GT (256x256)")
            axes[0].axis('off')
            
            axes[1].imshow(lr_bicubic, cmap='gray', vmin=0, vmax=1)
            axes[1].set_title(f"Bicubic 2x\nPSNR: {metrics['psnr']:.2f} dB")
            axes[1].axis('off')
            
            diff = np.abs(gt_arr - np.clip(lr_bicubic, 0, 1))
            im_diff = axes[2].imshow(diff, cmap='inferno', vmin=0, vmax=0.5)
            axes[2].set_title("Abs Difference")
            axes[2].axis('off')
            plt.colorbar(im_diff, ax=axes[2])
            
            plt.tight_layout()
            plt.savefig(examples_dir / f"bicubic_{fname.replace('.npy', '.png')}", dpi=150)
            plt.close()

    df = pd.DataFrame(results)
    
    mean_psnr = float(df["psnr"].mean())
    std_psnr = float(df["psnr"].std())
    mean_ssim = float(df["ssim"].mean())
    std_ssim = float(df["ssim"].std())
    mean_lpips = float(df["lpips"].mean())
    std_lpips = float(df["lpips"].std())
    
    # Save CSV & JSON
    df.to_csv(output_dir / "metrics.csv", index=False)
    
    summary_metrics = {
        "num_val_images": len(val_files),
        "psnr": {"mean": mean_psnr, "std": std_psnr, "min": float(df["psnr"].min()), "max": float(df["psnr"].max())},
        "ssim": {"mean": mean_ssim, "std": std_ssim, "min": float(df["ssim"].min()), "max": float(df["ssim"].max())},
        "lpips": {"mean": mean_lpips, "std": std_lpips, "min": float(df["lpips"].min()), "max": float(df["lpips"].max())}
    }
    
    with open(output_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary_metrics, f, indent=4)
        
    # Save markdown report
    report_md = f"""# Bicubic Baseline Evaluation Report

## Validation Benchmark Summary
- **Validation Dataset Size**: {len(val_files)} images
- **Interpolation Method**: Bicubic Interpolation ($2.0\\times$ Spatial Upsampling)

| Metric | Mean | Std | Min | Max |
| :--- | :--- | :--- | :--- | :--- |
| **PSNR (dB)** | **{mean_psnr:.4f}** | {std_psnr:.4f} | {df['psnr'].min():.4f} | {df['psnr'].max():.4f} |
| **SSIM** | **{mean_ssim:.4f}** | {std_ssim:.4f} | {df['ssim'].min():.4f} | {df['ssim'].max():.4f} |
| **LPIPS** | **{mean_lpips:.4f}** | {std_lpips:.4f} | {df['lpips'].min():.4f} | {df['lpips'].max():.4f} |

## Evaluation Notes
1. Bicubic interpolation performs spatial upsampling without explicit denoising, serving as the quantitative lower bound.
2. LPIPS computed using AlexNet backbone with single-channel grayscale replicated to 3 channels and scaled to $[-1, 1]$.
"""
    with open(output_dir / "baseline_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)
        
    print("\n" + "=" * 70)
    print("BICUBIC BASELINE RESULTS")
    print(f"PSNR : {mean_psnr:.4f} dB ± {std_psnr:.4f}")
    print(f"SSIM : {mean_ssim:.4f} ± {std_ssim:.4f}")
    print(f"LPIPS: {mean_lpips:.4f} ± {std_lpips:.4f}")
    print(f"Report saved to: {output_dir / 'baseline_report.md'}")
    print("=" * 70)

if __name__ == "__main__":
    run_bicubic_baseline()
