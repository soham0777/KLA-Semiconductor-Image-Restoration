# Reproducibility Guide

## 1. Reproducible Environment & Seed
Fixed seed `42` is enforced across Python `random`, `numpy.random`, and dataset splitting.

## 2. Execution Commands

### Reproducible Training
```bash
python scripts/train_final.py
```

### Model Evaluation
```bash
python evaluate.py --gt_dir "path/to/GT" --pred_dir "path/to/Predictions"
```

### Standalone Inference
```bash
python inference.py --input_dir "path/to/NoisyLR" --output_dir "path/to/SaveOutputs" --checkpoint "experiments/final/best_model.npz"
```
