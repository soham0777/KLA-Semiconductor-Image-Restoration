import os
import sys
import argparse
import numpy as np
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.metrics import compute_all_metrics

def parse_args():
    parser = argparse.ArgumentParser(description="Evaluation Tool for Restored Semiconductor Inspection Images")
    parser.add_argument("--gt_dir", type=str, required=True, help="Directory containing Ground Truth .npy images")
    parser.add_argument("--pred_dir", type=str, required=True, help="Directory containing Restored prediction .npy images")
    parser.add_argument("--device", type=str, default="cpu", help="Device target for evaluation (cpu or cuda)")
    parser.add_argument("--output_json", type=str, default=r"results/evaluation_metrics.json", help="Path to save output evaluation metrics JSON")
    return parser.parse_args()

def run_evaluation():
    args = parse_args()
    gt_dir = Path(args.gt_dir)
    pred_dir = Path(args.pred_dir)
    
    if not gt_dir.exists() or not pred_dir.exists():
        print(f"[ERROR] Directory does not exist: GT={gt_dir}, Pred={pred_dir}")
        sys.exit(1)
        
    gt_files = sorted(list(gt_dir.glob("*.npy")))
    pred_files = sorted(list(pred_dir.glob("*.npy")))
    
    print("=" * 80)
    print("RESTORATION METRICS EVALUATION")
    print(f"GT Directory   : {gt_dir} ({len(gt_files)} files)")
    print(f"Pred Directory : {pred_dir} ({len(pred_files)} files)")
    print("=" * 80)
    
    pred_dict = {f.name: f for f in pred_files}
    psnr_l, ssim_l, lpips_l = [], [], []
    
    eval_count = 0
    for gt_path in gt_files:
        if gt_path.name in pred_dict:
            gt_arr = np.load(gt_path)
            pred_arr = np.load(pred_dict[gt_path.name])
            
            while gt_arr.ndim > 2:
                gt_arr = gt_arr.squeeze(0)
            while pred_arr.ndim > 2:
                pred_arr = pred_arr.squeeze(0)
                
            pred_clipped = np.clip(pred_arr, 0.0, 1.0)
            
            m = compute_all_metrics(gt_arr, pred_clipped, device=args.device)
            psnr_l.append(m["psnr"])
            ssim_l.append(m["ssim"])
            lpips_l.append(m["lpips"])
            eval_count += 1

    if eval_count == 0:
        print("[ERROR] No matching filenames found between GT and Pred directories.")
        sys.exit(1)
        
    results = {
        "num_evaluated_pairs": eval_count,
        "psnr_mean": float(np.mean(psnr_l)),
        "psnr_std": float(np.std(psnr_l)),
        "ssim_mean": float(np.mean(ssim_l)),
        "ssim_std": float(np.std(ssim_l)),
        "lpips_mean": float(np.mean(lpips_l)),
        "lpips_std": float(np.std(lpips_l))
    }
    
    os.makedirs(Path(args.output_json).parent, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)
        
    print("\nEVALUATION RESULTS:")
    print(f"  PSNR  : {results['psnr_mean']:.4f} dB (std: {results['psnr_std']:.4f})")
    print(f"  SSIM  : {results['ssim_mean']:.4f} (std: {results['ssim_std']:.4f})")
    print(f"  LPIPS : {results['lpips_mean']:.4f} (std: {results['lpips_std']:.4f})")
    print(f"\nReport saved to: {args.output_json}")

if __name__ == "__main__":
    run_evaluation()
