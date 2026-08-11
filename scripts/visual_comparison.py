import os
import sys
import json
import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.ndimage import zoom

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.dataset import SemiconRestorationDataset
from src.metrics import compute_all_metrics

def upsample_bicubic(arr, target_shape=(256, 256)):
    zoom_factors = (target_shape[0] / arr.shape[0], target_shape[1] / arr.shape[1])
    return zoom(arr, zoom_factors, order=3)

def generate_comparisons():
    parser = argparse.ArgumentParser(description="Generate Visual Comparisons for Phase 2I")
    parser.add_argument("--train-dir", type=str, default="data/train")
    parser.add_argument("--split-json", type=str, default=r"configs/dataset_split.json")
    parser.add_argument("--model-weights", type=str, default=r"experiments/exp_001_baseline_cnn/best_model.pth")
    parser.add_argument("--output-dir", type=str, default=r"results/comparisons")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)

    val_dataset = SemiconRestorationDataset(train_dir=args.train_dir, split_json=args.split_json, is_val=True)
    
    try:
        import torch
        from src.model import LightweightRestorationCNN
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = LightweightRestorationCNN().to(device)
        model.load_state_dict(torch.load(args.model_weights, map_location=device))
        model.eval()
        use_torch = True
    except Exception:
        from src.model_pure import PureCNNRestorationModel
        model = PureCNNRestorationModel(seed=42)
        use_torch = False
        device = 'cpu'

    eval_count = min(30, len(val_dataset))
    print(f"Evaluating {eval_count} validation samples for visual comparison generation...")

    eval_records = []
    
    for idx in range(eval_count):
        lr_tensor, gt_tensor, fname = val_dataset[idx]
        gt_arr = gt_tensor.numpy()[0]
        lr_arr = lr_tensor.numpy()[0]
        
        if use_torch:
            with torch.no_grad():
                lr_b = torch.from_numpy(lr_arr).unsqueeze(0).unsqueeze(0).to(device)
                cnn_arr = model(lr_b)[0, 0].cpu().numpy()
        else:
            cnn_arr = model.forward(lr_arr)[0, 0]
            
        bicubic_arr = upsample_bicubic(lr_arr, target_shape=gt_arr.shape)
        
        bicubic_m = compute_all_metrics(gt_arr, bicubic_arr, device=device)
        cnn_m = compute_all_metrics(gt_arr, cnn_arr, device=device)
        
        eval_records.append({
            "idx": idx,
            "fname": fname,
            "gt_arr": gt_arr,
            "lr_arr": lr_arr,
            "bicubic_arr": bicubic_arr,
            "cnn_arr": cnn_arr,
            "bicubic_psnr": bicubic_m["psnr"],
            "cnn_psnr": cnn_m["psnr"],
            "cnn_ssim": cnn_m["ssim"],
            "cnn_lpips": cnn_m["lpips"],
            "psnr_gain": cnn_m["psnr"] - bicubic_m["psnr"]
        })

    eval_records.sort(key=lambda x: x["cnn_psnr"], reverse=True)
    
    best_samples = eval_records[:3]
    worst_samples = eval_records[-3:]
    rep_indices = np.linspace(0, len(eval_records)-1, 6, dtype=int)
    rep_samples = [eval_records[i] for i in rep_indices]

    all_selected = best_samples + worst_samples + rep_samples
    
    for rank, item in enumerate(all_selected):
        fig, axes = plt.subplots(1, 4, figsize=(16, 4))
        
        axes[0].imshow(item["gt_arr"], cmap='gray', vmin=0, vmax=1)
        axes[0].set_title("A. Ground Truth\n(256x256)")
        axes[0].axis('off')
        
        axes[1].imshow(item["lr_arr"], cmap='gray', vmin=0, vmax=1)
        axes[1].set_title("B. NoisyLR Input\n(128x128)")
        axes[1].axis('off')
        
        axes[2].imshow(item["bicubic_arr"], cmap='gray', vmin=0, vmax=1)
        axes[2].set_title(f"C. Bicubic 2x Baseline\nPSNR: {item['bicubic_psnr']:.2f} dB")
        axes[2].axis('off')
        
        axes[3].imshow(np.clip(item["cnn_arr"], 0, 1), cmap='gray', vmin=0, vmax=1)
        axes[3].set_title(f"D. CNN Baseline Restored\nPSNR: {item['cnn_psnr']:.2f} dB (+{item['psnr_gain']:.2f} dB)")
        axes[3].axis('off')
        
        plt.suptitle(f"Visual Comparison: {item['fname']} | SSIM: {item['cnn_ssim']:.4f} | LPIPS: {item['cnn_lpips']:.4f}", fontsize=13, fontweight='bold')
        plt.tight_layout()
        
        save_path = output_dir / f"comparison_{rank+1:02d}_{item['fname'].replace('.npy', '.png')}"
        plt.savefig(save_path, dpi=180, bbox_inches='tight')
        plt.close()

    print(f"Generated {len(all_selected)} multi-panel visual comparison figures in: {output_dir}")

if __name__ == "__main__":
    generate_comparisons()
