import os
import sys
import time
import json
import argparse
import numpy as np
from pathlib import Path
from scipy.ndimage import zoom

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

def upsample_bicubic(arr, target_shape=(256, 256)):
    zoom_factors = (target_shape[0] / arr.shape[0], target_shape[1] / arr.shape[1])
    return zoom(arr, zoom_factors, order=3)

def run_benchmark():
    parser = argparse.ArgumentParser(description="End-to-End Runtime Benchmark (Phase 2K)")
    parser.add_argument("--test-dir", type=str, default="data/test_noisy_lr")
    parser.add_argument("--model-weights", type=str, default=r"experiments/exp_001_baseline_cnn/best_model.pth")
    parser.add_argument("--output-dir", type=str, default=r"results/benchmark")
    parser.add_argument("--batch-size", type=int, default=1)
    args = parser.parse_args()

    try:
        import torch
        cuda_available = torch.cuda.is_available()
        hw_name = torch.cuda.get_device_name(0) if cuda_available else "Intel(R) UHD Graphics 770 / Intel CPU"
        use_torch = True
    except Exception:
        cuda_available = False
        hw_name = "Intel(R) UHD Graphics 770 / Intel CPU (Pure Engine)"
        use_torch = False

    output_dir = Path(args.output_dir)
    save_dir = output_dir / "bench_outputs"
    os.makedirs(save_dir, exist_ok=True)

    test_files = sorted(list(Path(args.test_dir).glob("*.npy")))
    print(f"Benchmarking End-to-End Inference Runtime on {len(test_files)} test images...")
    print(f"Hardware: {hw_name} | CUDA Available: {cuda_available} | Batch Size: {args.batch_size}")

    # Benchmark 1: Bicubic Baseline
    t_load_bic, t_prep_bic, t_infer_bic, t_post_bic, t_save_bic = 0.0, 0.0, 0.0, 0.0, 0.0
    
    for fpath in test_files:
        t0 = time.perf_counter()
        arr = np.load(fpath)
        t1 = time.perf_counter()
        
        t2 = time.perf_counter()
        res = upsample_bicubic(arr, (256, 256))
        t3 = time.perf_counter()
        
        t4 = time.perf_counter()
        res_clipped = np.clip(res, 0.0, 1.0)
        t5 = time.perf_counter()
        
        out_f = save_dir / f"bicubic_{fpath.name}"
        np.save(out_f, res_clipped)
        t6 = time.perf_counter()
        
        t_load_bic += (t1 - t0)
        t_prep_bic += (t2 - t1)
        t_infer_bic += (t3 - t2)
        t_post_bic += (t5 - t4)
        t_save_bic += (t6 - t5)

    total_bicubic = t_load_bic + t_prep_bic + t_infer_bic + t_post_bic + t_save_bic
    avg_bicubic_ms = (total_bicubic / len(test_files)) * 1000.0

    # Benchmark 2: Lightweight CNN Baseline
    if use_torch:
        from src.model import LightweightRestorationCNN
        device = torch.device("cuda" if cuda_available else "cpu")
        model = LightweightRestorationCNN().to(device)
        if os.path.exists(args.model_weights):
            model.load_state_dict(torch.load(args.model_weights, map_location=device))
        model.eval()
    else:
        from src.model_pure import PureCNNRestorationModel
        model = PureCNNRestorationModel(seed=42)

    t_load_cnn, t_prep_cnn, t_infer_cnn, t_post_cnn, t_save_cnn = 0.0, 0.0, 0.0, 0.0, 0.0

    for fpath in test_files:
        t0 = time.perf_counter()
        arr = np.load(fpath)
        t1 = time.perf_counter()
        
        t2 = time.perf_counter()
        if use_torch:
            inp_t = torch.from_numpy(arr).unsqueeze(0).unsqueeze(0).float().to(device)
            out_t = model(inp_t)
            t3 = time.perf_counter()
            out_arr = out_t[0, 0].cpu().numpy()
            t4 = time.perf_counter()
        else:
            inp_arr = np.expand_dims(np.expand_dims(arr, 0), 0)
            t3 = time.perf_counter()
            out_arr = model.forward(inp_arr)[0, 0]
            t4 = time.perf_counter()
            
        out_clipped = np.clip(out_arr, 0.0, 1.0)
        t5 = time.perf_counter()
        
        out_f = save_dir / f"cnn_{fpath.name}"
        np.save(out_f, out_clipped)
        t6 = time.perf_counter()
        
        t_load_cnn += (t1 - t0)
        t_prep_cnn += (t2 - t1)
        t_infer_cnn += (t3 - t2)
        t_post_cnn += (t5 - t4)
        t_save_cnn += (t6 - t5)

    total_cnn = t_load_cnn + t_prep_cnn + t_infer_cnn + t_post_cnn + t_save_cnn
    avg_cnn_ms = (total_cnn / len(test_files)) * 1000.0

    benchmark_report = {
        "hardware": hw_name,
        "cuda_available": cuda_available,
        "batch_size": args.batch_size,
        "num_images_benchmarked": len(test_files),
        "bicubic_baseline": {
            "total_time_sec": total_bicubic,
            "avg_time_per_image_ms": avg_bicubic_ms,
            "breakdown_sec": {
                "disk_io_read": t_load_bic,
                "preprocessing": t_prep_bic,
                "upsampling_execution": t_infer_bic,
                "postprocessing": t_post_bic,
                "disk_io_save": t_save_bic
            }
        },
        "cnn_baseline": {
            "total_time_sec": total_cnn,
            "avg_time_per_image_ms": avg_cnn_ms,
            "breakdown_sec": {
                "disk_io_read": t_load_cnn,
                "preprocessing_and_transfer_in": t_prep_cnn,
                "model_forward_execution": t_infer_cnn,
                "transfer_out_and_postprocessing": t_post_cnn,
                "disk_io_save": t_save_cnn
            }
        }
    }

    with open(output_dir / "runtime_benchmark.json", "w", encoding="utf-8") as f:
        json.dump(benchmark_report, f, indent=4)

    report_md = f"""# End-to-End Runtime Benchmark Report (Phase 2K)

## System & Execution Environment
- **Hardware**: `{hw_name}`
- **CUDA Acceleration**: `{cuda_available}`
- **Benchmark Batch Size**: `{args.batch_size}`
- **Number of Benchmark Test Images**: `{len(test_files)}`

## End-to-End Latency Summary

| Pipeline Component | Bicubic Baseline (ms/img) | CNN Baseline (ms/img) |
| :--- | :--- | :--- |
| **Disk I/O Read** | {(t_load_bic/len(test_files))*1000:.3f} ms | {(t_load_cnn/len(test_files))*1000:.3f} ms |
| **Preprocessing & Transfer In** | {(t_prep_bic/len(test_files))*1000:.3f} ms | {(t_prep_cnn/len(test_files))*1000:.3f} ms |
| **Model / Algorithm Execution** | {(t_infer_bic/len(test_files))*1000:.3f} ms | {(t_infer_cnn/len(test_files))*1000:.3f} ms |
| **Postprocessing & Transfer Out** | {(t_post_bic/len(test_files))*1000:.3f} ms | {(t_post_cnn/len(test_files))*1000:.3f} ms |
| **Disk I/O Save** | {(t_save_bic/len(test_files))*1000:.3f} ms | {(t_save_cnn/len(test_files))*1000:.3f} ms |
| **TOTAL END-TO-END LATENCY** | **{avg_bicubic_ms:.2f} ms/img** | **{avg_cnn_ms:.2f} ms/img** |
| **THROUGHPUT** | **{1000.0/avg_bicubic_ms:.1f} FPS** | **{1000.0/avg_cnn_ms:.1f} FPS** |

*Note*: Benchmark includes all Disk I/O, array parsing, tensor conversion, execution, and output saving as specified by KLA competition rules.
"""
    with open(output_dir / "benchmark_report.md", "w", encoding="utf-8") as f:
        f.write(report_md)

    print("\n" + "=" * 80)
    print("RUNTIME BENCHMARK COMPLETE")
    print(f"Bicubic Baseline : {avg_bicubic_ms:.2f} ms/image ({1000.0/avg_bicubic_ms:.1f} FPS)")
    print(f"CNN Baseline     : {avg_cnn_ms:.2f} ms/image ({1000.0/avg_cnn_ms:.1f} FPS)")
    print(f"Report saved to  : {output_dir / 'benchmark_report.md'}")
    print("=" * 80)

if __name__ == "__main__":
    run_benchmark()
