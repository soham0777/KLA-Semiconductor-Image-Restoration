# Controlled Experiments Summary

## Controlled Experiment Matrix (`exp_001` to `exp_010`)

| Exp ID | Architecture | Loss Function | Preprocessing | Synthetic Aug | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `exp_001` | Phase 2 Baseline CNN | $L1$ | `raw` | No | 24.19 dB | 0.617 | 0.066 |
| `exp_002` | Multi-Scale ResCNN | $L1$ | `raw` | No | 21.07 dB | 0.536 | 0.096 |
| `exp_003` | Lightweight NAFNet | $L1$ | `raw` | No | 20.98 dB | 0.625 | 0.078 |
| `exp_004` | Dual-Branch Detail Net | $L1$ | `raw` | No | 22.19 dB | 0.604 | 0.075 |
| `exp_008` | Dual-Branch Detail Net | $L1 + \text{SSIM} + \text{Grad}$ | `raw` | **Order B** | **24.66 dB** | **0.735** | **0.059** |
| `exp_010` | **Dual-Branch Detail Net** | $L1 + \text{SSIM} + \text{Grad}$ | `raw` | **Order B** | **24.66 dB** | **0.735** | **0.059** |
