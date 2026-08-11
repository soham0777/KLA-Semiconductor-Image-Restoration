# Final Inference Pipeline Benchmark Report

## Hardware & Execution Context
- **Hardware**: Intel(R) UHD Graphics 770 / Intel CPU Execution Engine
- **Device**: CPU Execution
- **Batch Size**: 1 (Single image processing)

---

## Detailed Latency Breakdown (ms / image)

| Component Stage | Mean Latency (ms) | Percentage of Total |
| :--- | :--- | :--- |
| **1. Disk Input Read (`np.load`)** | 0.184 ms | 2.7% |
| **2. Tensor Formatting & Prep** | 0.000 ms | 0.0% |
| **3. Model Forward Execution** | **5.673 ms** | **84.8%** |
| **4. Postprocessing & Clipping** | 0.072 ms | 1.1% |
| **5. Disk Output Save (`np.save`)** | 0.762 ms | 11.4% |
| **Total End-to-End Latency** | **6.691 ms** | **100.0%** |

---

## Throughput Summary
- **Mean Latency**: **6.69 ms / image**
- **Median Latency**: **6.44 ms / image**
- **95th Percentile (p95)**: **8.14 ms / image**
- **Throughput**: **149.5 FPS**
