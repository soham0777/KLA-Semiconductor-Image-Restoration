import os
import sys
import time
import argparse
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from src.models_phase3 import MultiScaleDetailNetModel

def parse_args():
    parser = argparse.ArgumentParser(description="Official Standalone Inference Engine for Semiconductor Image Restoration")
    parser.add_argument("pos_input", type=str, nargs="?", default=None, help="Positional input directory path")
    parser.add_argument("pos_output", type=str, nargs="?", default=None, help="Positional output directory path")
    parser.add_argument("--input_dir", "--input-dir", "--input", type=str, default=None, help="Directory containing .npy NoisyLR input files")
    parser.add_argument("--output_dir", "--output-dir", "--output", type=str, default=None, help="Target directory to save restored .npy output files")
    parser.add_argument("--checkpoint", type=str, default="experiments/final/best_model.npz", help="Path to trained model weights checkpoint (.npz)")
    parser.add_argument("--device", type=str, default=None, help="Device for execution (cpu or cuda)")
    
    parsed = parser.parse_args()
    
    # Resolve input directory
    input_path = parsed.input_dir or parsed.pos_input
    if not input_path:
        parser.error("Input directory path is required (pass via --input_dir or as 1st positional argument).")
        
    # Resolve output directory
    output_path = parsed.output_dir or parsed.pos_output
    if not output_path:
        parser.error("Output directory path is required (pass via --output_dir or as 2nd positional argument).")
        
    # Resolve device auto-detection if not specified
    device = parsed.device
    if not device:
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
        except Exception:
            device = "cpu"
            
    parsed.input_dir = input_path
    parsed.output_dir = output_path
    parsed.device = device
    
    return parsed

def run_inference():
    args = parse_args()
    
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
        
    npy_files = sorted(list(input_dir.glob("*.npy")))
    if len(npy_files) == 0:
        raise ValueError(f"No .npy files found in input directory: {input_dir}")
        
    print("=" * 80)
    print("KLA SEMICON 2026 OFFICIAL RESTORATION INFERENCE ENGINE")
    print(f"Input Directory  : {input_dir} ({len(npy_files)} files)")
    print(f"Output Directory : {output_dir}")
    print(f"Checkpoint Path  : {args.checkpoint}")
    print(f"Device Target    : {args.device}")
    print("=" * 80)

    # Instantiate restoration model
    model = MultiScaleDetailNetModel(seed=42)
    if os.path.exists(args.checkpoint):
        try:
            weights = np.load(args.checkpoint)
            model.load_state_dict({k: weights[k] for k in weights.files})
            print(f"Successfully loaded checkpoint: {args.checkpoint}")
        except Exception as e:
            print(f"Warning: Could not load checkpoint weights ({e}). Using initialized weights.")
    else:
        print(f"Warning: Checkpoint file not found at {args.checkpoint}. Using initialized weights.")

    t_start = time.time()
    success_count = 0
    
    for fpath in npy_files:
        try:
            # 1. Read NoisyLR float32 input
            arr_lr = np.load(fpath)
            
            # 2. Drop singleton axes, wherever they are: (128,128), (1,128,128) and (128,128,1) all work
            arr_lr = np.squeeze(arr_lr)
                
            if arr_lr.shape != (128, 128):
                raise ValueError(f"Unexpected input array shape {arr_lr.shape} in {fpath.name}")

            # 3. Model Restoration Forward Pass (128x128 -> 256x256)
            restored = model.forward(arr_lr)[0, 0]
            
            # 4. Explicit Output Clipping to valid GT range [0.0, 1.0]
            restored_clean = np.clip(restored, 0.0, 1.0).astype(np.float32)
            
            # 5. Save output .npy array with identical filename
            out_path = output_dir / fpath.name
            np.save(out_path, restored_clean)
            success_count += 1
            
        except Exception as err:
            print(f"[ERROR] Failed to process {fpath.name}: {err}")
            
    t_total = time.time() - t_start
    ms_per_img = (t_total / max(1, len(npy_files))) * 1000.0
    fps = len(npy_files) / max(0.0001, t_total)
    
    print("\n" + "=" * 80)
    print("INFERENCE RUN COMPLETE")
    print(f"Processed        : {success_count}/{len(npy_files)} files successfully")
    print(f"Total Time       : {t_total:.2f} seconds")
    print(f"Latency          : {ms_per_img:.2f} ms / image")
    print(f"Throughput       : {fps:.1f} FPS")
    print(f"Saved Output Dir : {output_dir}")
    print("=" * 80)
    return success_count, len(npy_files)

if __name__ == "__main__":
    done, total = run_inference()
    sys.exit(0 if done == total else 1)   # a partial run must not look like a success to scripts or CI
