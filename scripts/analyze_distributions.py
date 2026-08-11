import os
import sys
import json
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Value Distribution Analysis for KLA Challenge")
    parser.add_argument("--train-dir", type=str, default="data/train", help="Path to training data directory")
    parser.add_argument("--test-dir", type=str, default="data/test_noisy_lr", help="Path to test data directory")
    parser.add_argument("--output-img", type=str, default=r"results/dataset_visualization/value_distribution.png", help="Output histogram image path")
    parser.add_argument("--output-json", type=str, default=r"data_reports/value_distribution_report.json", help="Output JSON report path")
    return parser.parse_args()

def compute_dist_stats(files, sample_size=500):
    sampled_files = files[:sample_size] if len(files) > sample_size else files
    
    all_vals = []
    per_image_means = []
    per_image_stds = []
    per_image_mins = []
    per_image_maxs = []
    
    for f in sampled_files:
        arr = np.load(f)
        all_vals.append(arr.flatten())
        per_image_means.append(float(np.mean(arr)))
        per_image_stds.append(float(np.std(arr)))
        per_image_mins.append(float(np.min(arr)))
        per_image_maxs.append(float(np.max(arr)))
        
    all_vals_cat = np.concatenate(all_vals)
    
    percentile_keys = [0.1, 1.0, 5.0, 25.0, 50.0, 75.0, 95.0, 99.0, 99.9]
    percentiles_calc = np.percentile(all_vals_cat, percentile_keys)
    percentiles_dict = {f"p_{p}": float(v) for p, v in zip(percentile_keys, percentiles_calc)}
    
    total_count = len(all_vals_cat)
    pct_less_0 = float(np.sum(all_vals_cat < 0) / total_count * 100)
    pct_between_0_1 = float(np.sum((all_vals_cat >= 0) & (all_vals_cat <= 1.0)) / total_count * 100)
    pct_greater_1 = float(np.sum(all_vals_cat > 1.0) / total_count * 100)
    
    return {
        "count": len(files),
        "sampled_count": len(sampled_files),
        "mean": float(np.mean(all_vals_cat)),
        "std": float(np.std(all_vals_cat)),
        "min": float(np.min(all_vals_cat)),
        "max": float(np.max(all_vals_cat)),
        "percentiles": percentiles_dict,
        "out_of_bounds_percentages": {
            "less_than_0": pct_less_0,
            "between_0_and_1": pct_between_0_1,
            "greater_than_1": pct_greater_1
        },
        "per_image_stats": {
            "mean_of_means": float(np.mean(per_image_means)),
            "mean_of_stds": float(np.mean(per_image_stds)),
            "min_of_mins": float(np.min(per_image_mins)),
            "max_of_maxs": float(np.max(per_image_maxs))
        }
    }, all_vals_cat

def run_distribution_analysis():
    args = parse_args()
    
    gt_dir = Path(args.train_dir) / "GT" if (Path(args.train_dir) / "GT").exists() else Path(args.train_dir)
    train_lr_dir = Path(args.train_dir) / "NoisyLR" if (Path(args.train_dir) / "NoisyLR").exists() else Path(args.train_dir)
    
    test_lr_dir = Path(args.test_dir)
    if (test_lr_dir / "NoisyLR").exists():
        test_lr_dir = test_lr_dir / "NoisyLR"
        
    gt_files = sorted(list(gt_dir.glob("*.npy")))
    train_lr_files = sorted(list(train_lr_dir.glob("*.npy")))
    test_lr_files = sorted(list(test_lr_dir.glob("*.npy")))
    
    print(f"Analyzing GT ({len(gt_files)} files), Train NoisyLR ({len(train_lr_files)} files), Test NoisyLR ({len(test_lr_files)} files)...")
    
    gt_stats, gt_vals = compute_dist_stats(gt_files)
    train_lr_stats, train_lr_vals = compute_dist_stats(train_lr_files)
    test_lr_stats, test_lr_vals = compute_dist_stats(test_lr_files)
    
    report_data = {
        "GT": gt_stats,
        "Train_NoisyLR": train_lr_stats,
        "Test_NoisyLR": test_lr_stats
    }
    
    # Save JSON report
    os.makedirs(Path(args.output_json).parent, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(report_data, f, indent=4)
    print(f"Saved distribution report to: {args.output_json}")
    
    # Plot Histograms
    os.makedirs(Path(args.output_img).parent, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    axes[0].hist(gt_vals, bins=100, color='crimson', alpha=0.7, density=True)
    axes[0].set_title(f"GT Value Distribution\n[Min: {gt_stats['min']:.2f}, Max: {gt_stats['max']:.2f}]")
    axes[0].set_xlabel("Pixel Value")
    axes[0].set_ylabel("Density")
    axes[0].grid(True, alpha=0.3)
    
    axes[1].hist(train_lr_vals, bins=100, color='navy', alpha=0.7, density=True)
    axes[1].axvline(0.0, color='red', linestyle='--', label='<0 bound')
    axes[1].axvline(1.0, color='red', linestyle='--', label='>1 bound')
    axes[1].set_title(f"Train NoisyLR Value Distribution\n[Min: {train_lr_stats['min']:.2f}, Max: {train_lr_stats['max']:.2f}]")
    axes[1].set_xlabel("Pixel Value")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    axes[2].hist(test_lr_vals, bins=100, color='darkgreen', alpha=0.7, density=True)
    axes[2].axvline(0.0, color='red', linestyle='--', label='<0 bound')
    axes[2].axvline(1.0, color='red', linestyle='--', label='>1 bound')
    axes[2].set_title(f"Test NoisyLR Value Distribution\n[Min: {test_lr_stats['min']:.2f}, Max: {test_lr_stats['max']:.2f}]")
    axes[2].set_xlabel("Pixel Value")
    axes[2].set_ylabel("Density")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(args.output_img, dpi=200)
    plt.close()
    print(f"Saved distribution plot to: {args.output_img}")

if __name__ == "__main__":
    run_distribution_analysis()
