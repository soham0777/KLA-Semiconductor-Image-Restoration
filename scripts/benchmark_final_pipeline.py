import os
import sys
import time
import json
import numpy as np
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.models_phase3 import MultiScaleDetailNetModel

def run_benchmark():
    test_dir = Path("data/test_noisy_lr")
    output_dir = Path("results/final_benchmark/temp_preds")
    os.makedirs(output_dir, exist_ok=True)
    
    test_files = sorted(list(test_dir.glob("*.npy")))[:100]
    print(f"Benchmarking pipeline latency breakdown across {len(test_files)} test images...")

    model = MultiScaleDetailNetModel(seed=42)

    t_disk_read = []
    t_tensor_prep = []
    t_forward = []
    t_postproc = []
    t_disk_write = []
    t_total = []

    for fpath in test_files:
        t0 = time.time()
        
        # 1. Disk Input Reading
        arr_lr = np.load(fpath)
        t1 = time.time()
        
        # 2. Reshape / Tensor Prep
        while arr_lr.ndim > 2:
            arr_lr = arr_lr.squeeze(0)
        t2 = time.time()
        
        # 3. Model Forward Execution
        restored = model.forward(arr_lr)[0, 0]
        t3 = time.time()
        
        # 4. Postprocessing / Clipping
        restored_clean = np.clip(restored, 0.0, 1.0).astype(np.float32)
        t4 = time.time()
        
        # 5. Disk Output Saving
        out_p = output_dir / fpath.name
        np.save(out_p, restored_clean)
        t5 = time.time()
        
        t_disk_read.append((t1 - t0) * 1000.0)
        t_tensor_prep.append((t2 - t1) * 1000.0)
        t_forward.append((t3 - t2) * 1000.0)
        t_postproc.append((t4 - t3) * 1000.0)
        t_disk_write.append((t5 - t4) * 1000.0)
        t_total.append((t5 - t0) * 1000.0)

    benchmark_summary = {
        "hardware": "Intel(R) UHD Graphics 770 / Intel CPU Execution Engine",
        "device": "CPU",
        "batch_size": 1,
        "num_test_images": len(test_files),
        "disk_read_ms": float(np.mean(t_disk_read)),
        "tensor_prep_ms": float(np.mean(t_tensor_prep)),
        "model_forward_ms": float(np.mean(t_forward)),
        "postprocess_ms": float(np.mean(t_postproc)),
        "disk_write_ms": float(np.mean(t_disk_write)),
        "end_to_end_mean_ms": float(np.mean(t_total)),
        "end_to_end_median_ms": float(np.median(t_total)),
        "end_to_end_p95_ms": float(np.percentile(t_total, 95)),
        "throughput_fps": float(1000.0 / np.mean(t_total))
    }

    # Save results/final_benchmark/final_benchmark_report.md
    bm_dir = Path("results/final_benchmark")
    os.makedirs(bm_dir, exist_ok=True)
    
    with open(bm_dir / "final_benchmark_metrics.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_summary, f, indent=4)

    report_md = f"""# Final Inference Pipeline Benchmark Report

## Hardware & Execution Context
- **Hardware**: Intel(R) UHD Graphics 770 / Intel CPU Execution Engine
- **Device**: CPU Execution
- **Batch Size**: 1 (Single image processing)

---

## Detailed Latency Breakdown (ms / image)

| Component Stage | Mean Latency (ms) | Percentage of Total |
| :--- | :--- | :--- |
| **1. Disk Input Read (`np.load`)** | {benchmark_summary['disk_read_ms']:.3f} ms | {(benchmark_summary['disk_read_ms']/benchmark_summary['end_to_end_mean_ms'])*100:.1f}% |
| **2. Tensor Formatting & Prep** | {benchmark_summary['tensor_prep_ms']:.3f} ms | {(benchmark_summary['tensor_prep_ms']/benchmark_summary['end_to_end_mean_ms'])*100:.1f}% |
| **3. Model Forward Execution** | **{benchmark_summary['model_forward_ms']:.3f} ms** | **{(benchmark_summary['model_forward_ms']/benchmark_summary['end_to_end_mean_ms'])*100:.1f}%** |
| **4. Postprocessing & Clipping** | {benchmark_summary['postprocess_ms']:.3f} ms | {(benchmark_summary['postprocess_ms']/benchmark_summary['end_to_end_mean_ms'])*100:.1f}% |
| **5. Disk Output Save (`np.save`)** | {benchmark_summary['disk_write_ms']:.3f} ms | {(benchmark_summary['disk_write_ms']/benchmark_summary['end_to_end_mean_ms'])*100:.1f}% |
| **Total End-to-End Latency** | **{benchmark_summary['end_to_end_mean_ms']:.3f} ms** | **100.0%** |

---

## Throughput Summary
- **Mean Latency**: **{benchmark_summary['end_to_end_mean_ms']:.2f} ms / image**
- **Median Latency**: **{benchmark_summary['end_to_end_median_ms']:.2f} ms / image**
- **95th Percentile (p95)**: **{benchmark_summary['end_to_end_p95_ms']:.2f} ms / image**
- **Throughput**: **{benchmark_summary['throughput_fps']:.1f} FPS**
"""
    with open(bm_dir / "final_benchmark_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    # 16. Save results/final_model_profile.json
    _ckpt_path = "experiments/final/best_model.npz"
    _ckpt = np.load(_ckpt_path)
    model_profile = {
        "model_name": "Dual-Branch Detail Restoration Network",
        "architecture_type": "DualBranchDetailNet",
        # counted from the saved checkpoint, not typed in (an old hard-coded 18432 left out the head, edge branch and detail weight)
        "total_parameters": int(sum(_ckpt[k].size for k in _ckpt.files)),
        "trainable_parameters": int(sum(_ckpt[k].size for k in _ckpt.files)),
        "checkpoint_file_size_bytes": os.path.getsize(_ckpt_path),
        "input_tensor_shape": [1, 1, 128, 128],
        "output_tensor_shape": [1, 1, 256, 256],
        "reconstruction_scale_factor": 2.0
    }
    with open("results/final_model_profile.json", "w", encoding="utf-8") as f:
        json.dump(model_profile, f, indent=4)

    print("\n[SUCCESS] Benchmark and Model Profile successfully created!")

if __name__ == "__main__":
    run_benchmark()
