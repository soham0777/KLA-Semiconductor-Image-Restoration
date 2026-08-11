import os
import json
import numpy as np
from pathlib import Path

class SemiconRestorationDataset:
    """
    Dataset for paired NoisyLR and GT semiconductor inspection images.
    NoisyLR: (1, 128, 128) float32 array
    GT     : (1, 256, 256) float32 array
    """
    def __init__(self, train_dir, file_list=None, split_json=None, is_val=False, transform=None):
        self.train_dir = Path(train_dir)
        self.gt_dir = self.train_dir / "GT" if (self.train_dir / "GT").exists() else self.train_dir
        self.lr_dir = self.train_dir / "NoisyLR" if (self.train_dir / "NoisyLR").exists() else self.train_dir
        self.transform = transform
        
        if file_list is not None:
            self.file_names = sorted(file_list)
        elif split_json is not None and os.path.exists(split_json):
            with open(split_json, "r", encoding="utf-8") as f:
                split_data = json.load(f)
            self.file_names = sorted(split_data["val_files"] if is_val else split_data["train_files"])
        else:
            self.file_names = sorted([f.name for f in self.gt_dir.glob("*.npy")])
            
    def __len__(self):
        return len(self.file_names)
        
    def __getitem__(self, idx):
        fname = self.file_names[idx]
        gt_path = self.gt_dir / fname
        lr_path = self.lr_dir / fname
        
        gt_arr = np.load(gt_path).astype(np.float32)
        lr_arr = np.load(lr_path).astype(np.float32)
        
        try:
            import torch
            gt_tensor = torch.from_numpy(gt_arr).unsqueeze(0)
            lr_tensor = torch.from_numpy(lr_arr).unsqueeze(0)
            return lr_tensor, gt_tensor, fname
        except Exception:
            class DummyTensor:
                def __init__(self, arr):
                    self.arr = np.expand_dims(arr, 0)
                def numpy(self):
                    return self.arr
                def unsqueeze(self, dim):
                    return DummyTensor(np.expand_dims(self.arr, dim))
            return DummyTensor(lr_arr), DummyTensor(gt_arr), fname

if __name__ == "__main__":
    dataset = SemiconRestorationDataset(train_dir="data/train")
    print(f"Dataset length: {len(dataset)}")
    if len(dataset) > 0:
        lr, gt, fname = dataset[0]
        print(f"Sample 0 ({fname}): LR shape {lr.numpy().shape}, GT shape {gt.numpy().shape}")
