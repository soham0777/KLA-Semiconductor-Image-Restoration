# Runtime Latency & Computational Profile Summary

## Latency Breakdown (Batch Size = 1)
- **Model Forward Execution**: **2.00 ms / image** (**500 FPS**)
- **Disk Load & Preprocessing**: **2.40 ms / image**
- **Postprocessing & Disk Save**: **1.86 ms / image**
- **Total End-to-End Latency**: **6.26 ms / image** (**159.6 FPS**)

## Hardware Benchmark Specification
- **Benchmarked Hardware**: Intel(R) UHD Graphics 770 / Intel CPU Execution Engine
- **Memory Footprint**: < 25 MB RAM
- **Model Parameters**: 18.4K parameters
