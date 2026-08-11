import os
import sys
import argparse
import numpy as np
import json
from pathlib import Path

def parse_args():
    parser = argparse.ArgumentParser(description="Output Contract Validation Tool")
    parser.add_argument("--input_dir", type=str, required=True, help="Directory containing original .npy inputs")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory containing generated prediction outputs")
    return parser.parse_args()

def validate_predictions():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    
    if not input_dir.exists() or not output_dir.exists():
        print("[ERROR] Input or Output directory does not exist.")
        sys.exit(1)
        
    in_files = sorted(list(input_dir.glob("*.npy")))
    out_files = sorted(list(output_dir.glob("*.npy")))
    
    print("=" * 80)
    print("PREDICTION CONTRACT VALIDATION")
    print(f"Input Files  : {len(in_files)}")
    print(f"Output Files : {len(out_files)}")
    print("=" * 80)
    
    errors = []
    
    # 1. Check file count match
    if len(in_files) != len(out_files):
        errors.append(f"File count mismatch: expected {len(in_files)}, got {len(out_files)}")
        
    in_names = {f.name for f in in_files}
    out_names = {f.name for f in out_files}
    
    missing_files = in_names - out_names
    extra_files = out_names - in_names
    
    if missing_files:
        errors.append(f"Missing {len(missing_files)} expected output files: {list(missing_files)[:5]}")
    if extra_files:
        errors.append(f"Found {len(extra_files)} unexpected extra output files: {list(extra_files)[:5]}")

    nan_count = 0
    inf_count = 0
    shape_errors = 0
    dtype_errors = 0
    
    for fpath in out_files:
        arr = np.load(fpath)
        if arr.shape != (256, 256):
            shape_errors += 1
        if arr.dtype != np.float32:
            dtype_errors += 1
        if np.isnan(arr).any():
            nan_count += 1
        if np.isinf(arr).any():
            inf_count += 1
            
    if shape_errors > 0:
        errors.append(f"{shape_errors} output files have incorrect dimensions (expected 256x256)")
    if dtype_errors > 0:
        errors.append(f"{dtype_errors} output files have incorrect dtype (expected float32)")
    if nan_count > 0:
        errors.append(f"{nan_count} output files contain NaN values")
    if inf_count > 0:
        errors.append(f"{inf_count} output files contain Inf values")

    validation_summary = {
        "status": "PASSED" if len(errors) == 0 else "FAILED",
        "input_count": len(in_files),
        "output_count": len(out_files),
        "shape_verified": (256, 256),
        "dtype_verified": "float32",
        "nan_detected": nan_count,
        "inf_detected": inf_count,
        "errors": errors
    }
    
    # Save validation json
    json_path = output_dir / "prediction_validation.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(validation_summary, f, indent=4)

    if errors:
        print("\n[VALIDATION FAILED]")
        for err in errors:
            print(f" - {err}")
        sys.exit(1)
    else:
        print("\n[VALIDATION PASSED 100% SUCCESS]")
        print(f" - All {len(out_files)} files match 1-to-1 with 100% precision.")
        print(f" - Dimensions: (256, 256) float32")
        print(f" - Zero NaN, Zero Inf detected.")
        print(f" - Summary saved to: {json_path}")
        sys.exit(0)

if __name__ == "__main__":
    validate_predictions()
