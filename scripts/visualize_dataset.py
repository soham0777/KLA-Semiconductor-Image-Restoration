import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import zoom

def parse_args():
    parser = argparse.ArgumentParser(description="Visual Dataset Analysis for KLA Semiconductor Image Restoration Challenge")
    parser.add_argument("--train-dir", type=str, default="data/train", help="Path to training data directory")
    parser.add_argument("--output-dir", type=str, default=r"results/dataset_visualization", help="Output directory for visualizations")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for selection")
    parser.add_argument("--num-samples", type=int, default=8, help="Number of sample pairs to visualize")
    return parser.parse_args()

def upsample_bicubic(arr, target_shape=(256, 256)):
    zoom_factors = (target_shape[0] / arr.shape[0], target_shape[1] / arr.shape[1])
    return zoom(arr, zoom_factors, order=3)

def run_visualization():
    args = parse_args()
    np.random.seed(args.seed)
    
    gt_dir = Path(args.train_dir) / "GT" if (Path(args.train_dir) / "GT").exists() else Path(args.train_dir)
    lr_dir = Path(args.train_dir) / "NoisyLR" if (Path(args.train_dir) / "NoisyLR").exists() else Path(args.train_dir)
    
    gt_files = sorted(list(gt_dir.glob("*.npy")))
    lr_files = sorted(list(lr_dir.glob("*.npy")))
    
    gt_dict = {f.name: f for f in gt_files}
    lr_dict = {f.name: f for f in lr_files}
    
    common_names = sorted(list(set(gt_dict.keys()).intersection(set(lr_dict.keys()))))
    print(f"Found {len(common_names)} matched training pairs for visual analysis.")
    
    # Pick diverse sample indices
    selected_indices = np.random.choice(len(common_names), size=min(args.num_samples, len(common_names)), replace=False)
    selected_names = [common_names[idx] for idx in selected_indices]
    
    output_dir = Path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    analysis_notes = []
    
    for idx, name in enumerate(selected_names):
        gt_arr = np.load(gt_dict[name])
        lr_arr = np.load(lr_dict[name])
        
        # Bicubic upsample for visual comparison
        lr_bicubic = upsample_bicubic(lr_arr, target_shape=gt_arr.shape)
        
        # Difference maps
        residual = gt_arr - lr_bicubic
        abs_diff = np.abs(gt_arr - lr_bicubic)
        
        # Plot multi-panel figure
        fig, axes = plt.subplots(1, 5, figsize=(20, 4.5))
        
        im0 = axes[0].imshow(gt_arr, cmap='gray', vmin=0, vmax=1)
        axes[0].set_title(f"A. Ground Truth\n[{gt_arr.min():.2f}, {gt_arr.max():.2f}]")
        axes[0].axis('off')
        
        im1 = axes[1].imshow(lr_arr, cmap='gray', vmin=0, vmax=1)
        axes[1].set_title(f"B. Original NoisyLR (128x128)\n[{lr_arr.min():.2f}, {lr_arr.max():.2f}]")
        axes[1].axis('off')
        
        im2 = axes[2].imshow(lr_bicubic, cmap='gray', vmin=0, vmax=1)
        axes[2].set_title(f"C. Bicubic 2x (256x256)\n[{lr_bicubic.min():.2f}, {lr_bicubic.max():.2f}]")
        axes[2].axis('off')
        
        im3 = axes[3].imshow(residual, cmap='seismic', vmin=-0.5, vmax=0.5)
        axes[3].set_title(f"D. Residual (GT - Bicubic)\nMean: {residual.mean():.4f}")
        axes[3].axis('off')
        plt.colorbar(im3, ax=axes[3], fraction=0.046, pad=0.04)
        
        im4 = axes[4].imshow(abs_diff, cmap='inferno', vmin=0, vmax=0.5)
        axes[4].set_title(f"E. Abs Diff |GT - Bicubic|\nMean: {abs_diff.mean():.4f}")
        axes[4].axis('off')
        plt.colorbar(im4, ax=axes[4], fraction=0.046, pad=0.04)
        
        plt.suptitle(f"Sample Pair: {name} (Idx: {selected_indices[idx]})", fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        out_filepath = output_dir / f"panel_{name.replace('.npy', '')}.png"
        plt.savefig(out_filepath, dpi=200, bbox_inches='tight')
        plt.close()
        
        print(f"Saved visual panel to {out_filepath}")
        
        analysis_notes.append({
            "filename": name,
            "gt_min": float(gt_arr.min()), "gt_max": float(gt_arr.max()),
            "lr_min": float(lr_arr.min()), "lr_max": float(lr_arr.max()),
            "lr_out_of_bounds_neg": float((lr_arr < 0).mean() * 100),
            "lr_out_of_bounds_pos": float((lr_arr > 1).mean() * 100),
            "abs_diff_mean": float(abs_diff.mean()),
            "abs_diff_std": float(abs_diff.std())
        })
        
    print("\nVisual dataset analysis complete.")

if __name__ == "__main__":
    run_visualization()
