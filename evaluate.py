import os
import sys
import argparse
import numpy as np
import json
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.metrics import compute_all_metrics
from inference import run_inference

def parse_args():
    parser = argparse.ArgumentParser(description="Official Evaluation & Inference Tool for Semiconductor Image Restoration")
    parser.add_argument("pos_arg1", type=str, nargs="?", default=None, help="First positional directory path")
    parser.add_argument("pos_arg2", type=str, nargs="?", default=None, help="Second positional directory path")
    parser.add_argument("--gt_dir", "--gt-dir", type=str, default=None, help="Directory containing Ground Truth .npy images")
    parser.add_argument("--pred_dir", "--pred-dir", type=str, default=None, help="Directory containing Restored prediction .npy images")
    parser.add_argument("--input_dir", "--input-dir", "--input", type=str, default=None, help="Directory containing NoisyLR input .npy images")
    parser.add_argument("--output_dir", "--output-dir", "--output", type=str, default=None, help="Target directory to save restored output .npy images")
    parser.add_argument("--device", type=str, default=None, help="Device target for evaluation (cpu or cuda)")
    parser.add_argument("--output_json", type=str, default="results/evaluation_metrics.json", help="Path to save output evaluation metrics JSON")
    
    parsed = parser.parse_args()
    
    # Auto-device detection
    if not parsed.device:
        try:
            import torch
            parsed.device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            parsed.device = "cpu"
            
    return parsed

def main():
    args = parse_args()
    
    # If input_dir and output_dir are supplied (or passed positionally), run inference!
    in_dir = args.input_dir or args.pos_arg1
    out_dir = args.output_dir or args.pos_arg2
    gt_dir_path = args.gt_dir
    pred_dir_path = args.pred_dir
    
    # Mode A: Quantitative Evaluation against GT (gt_dir and pred_dir provided)
    if gt_dir_path and pred_dir_path:
        gt_dir = Path(gt_dir_path)
        pred_dir = Path(pred_dir_path)
        
        if not gt_dir.exists() or not pred_dir.exists():
            print(f"[ERROR] Directory does not exist: GT={gt_dir}, Pred={pred_dir}")
            sys.exit(1)
            
        gt_files = sorted(list(gt_dir.glob("*.npy")))
        pred_files = sorted(list(pred_dir.glob("*.npy")))
        
        print("=" * 80)
        print("RESTORATION METRICS EVALUATION")
        print(f"GT Directory   : {gt_dir} ({len(gt_files)} files)")
        print(f"Pred Directory : {pred_dir} ({len(pred_files)} files)")
        print(f"Target Device  : {args.device}")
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
            print("[ERROR] Zero matching filenames found between GT and Prediction directories.")
            sys.exit(1)
            
        mean_psnr = float(np.mean(psnr_l))
        mean_ssim = float(np.mean(ssim_l))
        mean_lpips = float(np.mean(lpips_l))
        
        print("\n" + "=" * 80)
        print("QUANTITATIVE METRIC EVALUATION COMPLETE")
        print(f"Evaluated Pairs : {eval_count}")
        print(f"Mean PSNR       : {mean_psnr:.4f} dB (std: {np.std(psnr_l):.4f})")
        print(f"Mean SSIM       : {mean_ssim:.4f} (std: {np.std(ssim_l):.4f})")
        print(f"Mean LPIPS      : {mean_lpips:.4f} (std: {np.std(lpips_l):.4f})")
        print("=" * 80)
        
        os.makedirs(Path(args.output_json).parent, exist_ok=True)
        res_data = {
            "evaluated_pairs": eval_count,
            "mean_psnr": mean_psnr,
            "mean_ssim": mean_ssim,
            "mean_lpips": mean_lpips,
            "device": args.device
        }
        with open(args.output_json, "w") as f:
            json.dump(res_data, f, indent=4)
        print(f"Saved metrics JSON: {args.output_json}")

    # Mode B: Standalone Inference Run (input_dir and output_dir provided)
    elif in_dir and out_dir:
        sys.argv = [sys.argv[0], "--input_dir", in_dir, "--output_dir", out_dir, "--device", args.device]
        run_inference()
    else:
        print("[ERROR] Please provide either (--input_dir & --output_dir) for inference OR (--gt_dir & --pred_dir) for evaluation.")
        sys.exit(1)

if __name__ == "__main__":
    main()
