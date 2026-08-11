import os
import json
import argparse
import numpy as np
from pathlib import Path

def create_dataset_split():
    parser = argparse.ArgumentParser(description="Generate Dataset Split for KLA Challenge")
    parser.add_argument("--train-dir", type=str, default="data/train", help="Path to train dir")
    parser.add_argument("--output-json", type=str, default=r"configs/dataset_split.json", help="Output split json path")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--val-ratio", type=float, default=0.10, help="Validation ratio")
    args = parser.parse_args()

    gt_dir = Path(args.train_dir) / "GT" if (Path(args.train_dir) / "GT").exists() else Path(args.train_dir)
    gt_files = sorted([f.name for f in gt_dir.glob("*.npy")])
    
    np.random.seed(args.seed)
    shuffled = gt_files.copy()
    np.random.shuffle(shuffled)
    
    val_count = int(len(shuffled) * args.val_ratio)
    val_files = sorted(shuffled[:val_count])
    train_files = sorted(shuffled[val_count:])
    
    split_data = {
        "seed": args.seed,
        "total_pairs": len(gt_files),
        "train_count": len(train_files),
        "val_count": len(val_files),
        "train_files": train_files,
        "val_files": val_files
    }
    
    os.makedirs(Path(args.output_json).parent, exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(split_data, f, indent=4)
        
    print(f"Dataset split created: {len(train_files)} train, {len(val_files)} val. Saved to: {args.output_json}")

if __name__ == "__main__":
    create_dataset_split()
