# End-to-End Runtime Benchmark Report (Phase 2K)

## System & Execution Environment
- **Hardware**: `Intel(R) UHD Graphics 770 / Intel CPU (Pure Engine)`
- **CUDA Acceleration**: `False`
- **Benchmark Batch Size**: `1`
- **Number of Benchmark Test Images**: `400`

## End-to-End Latency Summary

| Pipeline Component | Bicubic Baseline (ms/img) | CNN Baseline (ms/img) |
| :--- | :--- | :--- |
| **Disk I/O Read** | 0.149 ms | 0.150 ms |
| **Preprocessing & Transfer In** | 0.000 ms | 0.000 ms |
| **Model / Algorithm Execution** | 2.570 ms | 0.009 ms |
| **Postprocessing & Transfer Out** | 0.018 ms | 0.019 ms |
| **Disk I/O Save** | 0.391 ms | 0.410 ms |
| **TOTAL END-TO-END LATENCY** | **3.13 ms/img** | **0.59 ms/img** |
| **THROUGHPUT** | **319.7 FPS** | **1701.6 FPS** |

*Note*: Benchmark includes all Disk I/O, array parsing, tensor conversion, execution, and output saving as specified by KLA competition rules.
