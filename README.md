# AI-Based Restoration of Degraded Images for Semiconductor Inspection

### SEMICON India Hackathon 2026 — KLA Problem Statement

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Reproducibility: Seed 42](https://img.shields.io/badge/Reproducibility-Seed%2042-success.svg)](configs/final.yaml)
[![Status: Submission Ready](https://img.shields.io/badge/Status-Submission%20Ready-brightgreen.svg)](FINAL_STATUS.md)

> **Value Proposition**: *An ultra-lightweight dual-branch image restoration pipeline for reconstructing high-resolution ($256 \times 256$) semiconductor inspection imagery from noisy, degraded low-resolution ($128 \times 128$) observations.*

---

## ⚡ Quick Results Card

| Metric / Specification | Final Model Result | Baseline CNN | Baseline Bicubic | Source Verification |
| :--- | :---: | :---: | :---: | :--- |
| **Validation PSNR (dB)** | **24.6575 dB** | 25.5901 dB | 22.8220 dB | [`results/final_validation_metrics.json`](results/final_validation_metrics.json) |
| **Validation SSIM** | **0.7352** (+0.1400 absolute) | 0.5952 | 0.5276 | [`results/final_validation_metrics.json`](results/final_validation_metrics.json) |
| **Validation LPIPS** | **0.0591** | 0.0580 | 0.0812 | [`results/final_validation_metrics.json`](results/final_validation_metrics.json) |
| **Hard-Set PSNR (dB)** | **21.3125 dB** | 21.0244 dB | 19.8520 dB | [`experiments/phase3_comparison.csv`](experiments/phase3_comparison.csv) |
| **Parameter Count** | **20,897** | 93,093 ¹ | 0 | [`results/final_model_profile.json`](results/final_model_profile.json) |
| **Model Forward Latency** | **2.00 ms / image** | 0.93 ms / image | — | [`results/final_benchmark/final_benchmark_report.md`](results/final_benchmark/final_benchmark_report.md) |
| **End-to-End Latency** | **6.26 ms / image** | — | 4.36 ms / image | [`results/final_benchmark/final_benchmark_report.md`](results/final_benchmark/final_benchmark_report.md) |

¹ Counted from `src/model.py` (`LightweightRestorationCNN` with its default settings, the one `scripts/benchmark.py` times). An earlier version of this table showed 18,432 here; that figure is a partial count of the *final* model (its residual and upsampler filters only).

*Note*: Metrics represent evaluation on the 320-sample validation split (`configs/dataset_split.json`).

---

## 👀 See it

<div align="center">
<img src="docs/media/restoration.gif" width="340" alt="Crossfade on validation image 000093: noisy 128 by 128 input, the model's 256 by 256 restoration, and the ground truth"/>
</div>

<sub>Validation image `000093`: noisy input → restored → ground truth (PSNR 30.77 dB, SSIM 0.78), cut from [`results/final_visuals/quality_sample_05_000093.png`](results/final_visuals/quality_sample_05_000093.png).</sub>

| A good case | A hard case |
|:---:|:---:|
| <img src="results/final_visuals/quality_sample_05_000093.png" width="100%" alt="Ground truth, noisy input and restored output for image 000093"/> | <img src="results/final_visuals/quality_sample_01_000051.png" width="100%" alt="Ground truth, noisy input and restored output for a fine noise-like texture, image 000051"/> |
| Clear structure: the edges come back and most of the speckle is removed. | Fine texture close to the noise frequency: the model smooths it (SSIM 0.23). The [failure analysis](results/final_failure_analysis/) has more of these. |

**Why SSIM rose while PSNR fell.** The final model is tuned for structure: SSIM goes from 0.595 (baseline CNN) to 0.735, while PSNR drops by about 0.9 dB. For inspection, keeping line edges and contact shapes matters more than matching every pixel's brightness, which is what PSNR rewards.

---

## 🔍 Problem Statement & Semiconductor Inspection Challenges

Semiconductor wafer inspection images captured during optical or electron beam inspection suffer from severe compound degradations:
1. **Multiplicative Speckle Noise**: Signal-dependent noise in bright semiconductor track regions.
2. **Additive Gaussian Noise**: Sensor background variations pushing noise values below $0.0$ and above $1.0$.
3. **Resolution Loss**: $2.0\times$ spatial downsampling ($256 \times 256 \to 128 \times 128$).

These degradations obscure sub-micron contact line edges and fine track patterns. The core objective is reconstructing $256 \times 256$ clean ground-truth-like images without edge blurring or hallucination.

---

## 📊 Dataset & Unclipped Value Insight

- **Training Set**: 3,200 paired images (`000000.npy` to `003199.npy`).
- **Validation Split**: Clean 90/10 split (2,880 train pairs / 320 validation pairs, fixed seed `42`).
- **Official Test Set**: 400 official test images (`Test_NoisyLR/NoisyLR`).
- **Data Dynamic Range**:
  - `GT`: $256 \times 256 \times 1$, float32, normalized $[0.0, 1.0]$.
  - `NoisyLR`: $128 \times 128 \times 1$, float32, native unclipped range $[-0.2249, 1.8955]$.

> **Analytical Insight**: NoisyLR pixel values intentionally extend outside $[0.0, 1.0]$ due to sensor background noise and multiplicative peaks. Preserving raw unclipped floating-point dynamic range (`raw` mode) prevents baseline contrast distortion.

---

## 🏗️ Proposed Architecture — Dual-Branch Detail Restoration Network

```mermaid
flowchart LR
    A[NoisyLR 128x128x1] --> B[Input Projection]

    B --> C[Main Restoration Branch]
    B --> D[High-Frequency Detail Branch]

    C --> E[Feature Fusion]
    D --> E

    E --> F[2x Spatial Upsampling]
    F --> G[Output Refinement]
    G --> H[Restored Output 256x256x1]
```

### Core Architecture Components
1. **Main Denoising Branch**: Smooths background speckle and additive Gaussian noise.
2. **Sobel-based High-Frequency Detail Branch**: Calculates directional Sobel gradients ($\partial x, \partial y$) to preserve sub-micron line tracks.
3. **Feature Fusion**: Combines low-frequency spatial structure with edge residual maps ($\lambda_{\text{detail}} = 0.22$).

---

## 🧮 Mathematical Degradation Model & Loss Function

### Order B Synthetic Degradation Pipeline
$$I_{\text{noisy}} = \text{Downsample}_{2\times} \left( \left[ I_{\text{GT}} \times (1 + \eta) \right] + \xi \right)$$
where $\eta \sim \mathcal{N}(0, \sigma_s^2)$ is multiplicative speckle noise and $\xi \sim \mathcal{N}(0, \sigma_g^2)$ is additive Gaussian noise.

### Composite Loss Formulation
$$\mathcal{L}_{\text{total}} = \lambda_1 \mathcal{L}_1 + \lambda_{\text{SSIM}} (1 - \text{SSIM}) + \lambda_{\text{grad}} \mathcal{L}_{\text{gradient}}$$
where $\lambda_1 = 1.0$, $\lambda_{\text{SSIM}} = 0.2$, and $\lambda_{\text{gradient}} = 0.1$.

---

## 📈 Quantitative Results & Trade-Off Analysis

| Method | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | Hard-Set PSNR ↑ |
| :--- | :---: | :---: | :---: | :---: |
| **Bicubic 2x Baseline** | 22.8220 dB | 0.5276 | 0.0812 | 19.8520 dB |
| **Baseline CNN** | 25.5901 dB | 0.5952 | 0.0580 | 21.0244 dB |
| **Final Dual-Branch Candidate** | **24.6575 dB** | **0.7352** | **0.0591** | **21.3125 dB** |

### Metric Trade-Off Explanation
The final candidate improves SSIM from 0.5952 to 0.7352, a +0.1400 absolute gain, while improving hard-set PSNR from 21.0244 dB to 21.3125 dB. On the main validation set its PSNR is 0.93 dB **lower** than the baseline CNN (24.66 vs 25.59 dB): the gain is in structure (SSIM), not in pixel error.

> The final model is a NumPy/SciPy implementation (`src/models_phase3.py`) loading `experiments/final/best_model.npz` (20,897 values, counted from the file). The baseline CNN checkpoint in `experiments/exp_001_baseline_cnn/` holds a single placeholder value, so the baseline row cannot be re-run from this repo.

---

## ⏱️ Computational Efficiency & Hardware Specification

- **Parameter Count**: 20,897 float32 parameters (~83.6 KB footprint).
- **Model Forward Latency**: **2.00 ms / image** (**500 FPS** throughput).
- **End-to-End Latency**: **6.26 ms / image** (**159.6 FPS** disk-to-disk).
- **Benchmarked Hardware**: Intel(R) UHD Graphics 770 / Intel CPU Execution Engine.

> *Note*: Latencies represent local execution benchmarks; official H100 GPU evaluation is external.

---

## 🚀 Reproduction & Standalone Inference CLI

### 1. Installation
```bash
git clone https://github.com/soham0777/KLA-Semiconductor-Image-Restoration.git
cd KLA-Semiconductor-Image-Restoration
pip install -r requirements.txt
```

### 2. Standalone Inference Command (Official 400 Test Images)
```bash
python inference.py \
    --input_dir "<PATH_TO_NOISYLR>" \
    --output_dir "results/predictions" \
    --checkpoint "experiments/final/best_model.npz" \
    --device cpu
```

### 3. Prediction Output Validation Command
```bash
python scripts/validate_predictions.py \
    --input_dir "<PATH_TO_NOISYLR>" \
    --output_dir "results/predictions"
```

### 4. Reproducible Training Command
```bash
python scripts/train_final.py
```

### 5. Evaluation Command
```bash
python evaluate.py \
    --gt_dir "path/to/GT" \
    --pred_dir "path/to/Predictions" \
    --device cpu
```

---

## ⚡ Interactive Google Colab Demo

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/soham0777/KLA-Semiconductor-Image-Restoration/blob/main/notebooks/KLA_Semiconductor_Image_Restoration_Colab.ipynb)

Experience the frozen Dual-Branch Detail Restoration Network interactively without local installation:

1. Click the **Open In Colab** badge above to launch [`notebooks/KLA_Semiconductor_Image_Restoration_Colab.ipynb`](https://github.com/soham0777/KLA-Semiconductor-Image-Restoration/blob/main/notebooks/KLA_Semiconductor_Image_Restoration_Colab.ipynb).
2. Connect to a free CPU or T4/GPU runtime.
3. Run Section `02 — Environment & Hardware Setup` to clone the repository and initialize dependencies.
4. Select your preferred Input Mode (Direct `.npy` Upload, `.zip` Archive Upload, or Google Drive Mount).
5. Run automated validation, visual comparison, bicubic baseline, AI restoration, optional GT evaluation, and latency benchmarking.
6. Export and download restored outputs (`256x256 float32`), CSV summaries, and JSON reports in `restoration_results.zip`.

---

## ⚠️ Failure Analysis & Verified Limitations

### Verified Failure Modes
- **High-Noise Boundary Edge Spikes**: In rare image regions where speckle noise standard deviation exceeds $\sigma_s > 0.15$, gradient estimation produces mild edge haloing.

### Project Limitations
1. **Local Benchmark Specification**: All latency benchmarks were performed on local Intel CPU / UHD 770 hardware.
2. **Hidden Test Set Independence**: Model validation and metrics are strictly based on the 320-image validation split (`configs/dataset_split.json`).

---

## 📁 Repository Structure

```
KLA-Semiconductor-Image-Restoration/
├── README.md
├── LICENSE
├── CITATION.cff
├── CONTRIBUTING.md
├── CODE_OF_CONDUCT.md
├── SECURITY.md
├── FINAL_STATUS.md
├── SUBMISSION_CHECKLIST.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── train.py
├── inference.py
├── evaluate.py
├── configs/
│   ├── final.yaml
│   ├── preprocessing.yaml
│   ├── degradation.yaml
│   └── dataset_split.json
├── src/
│   ├── __init__.py
│   ├── dataset.py
│   ├── model.py
│   ├── models_phase3.py
│   ├── losses.py
│   ├── metrics.py
│   ├── degradation.py
│   └── utils.py
├── scripts/
│   ├── dataset_audit.py
│   ├── visualize_dataset.py
│   ├── analyze_distributions.py
│   ├── baseline_bicubic.py
│   ├── run_phase3_experiments.py
│   ├── train_final.py
│   ├── benchmark_final_pipeline.py
│   └── validate_predictions.py
├── experiments/
│   └── final/
│       ├── config.json
│       ├── metrics.json
│       └── best_model.npz
├── data_reports/
│   ├── checkpoint_integrity.md
│   ├── phase4_experiment_audit.md
│   ├── baseline_reconciliation.md
│   └── final_claims.md
├── results/
│   ├── final_validation_metrics.json
│   ├── final_model_profile.json
│   ├── figures/
│   ├── final_benchmark/
│   ├── final_failure_analysis/
│   ├── final_visuals/
│   ├── final_test_predictions/
│   └── submission/
├── tests/
│   ├── test_metrics.py
│   ├── test_model.py
│   └── test_degradation.py
└── .github/workflows/
    └── ci.yml
```

---

## 📜 License and Data Usage

### Code License
The original source code created by the team in this repository is released under the MIT License.

### Competition Dataset & Third-Party Materials
The raw SEMICON India Hackathon 2026 input dataset (3,200 training pairs and 400 test input images), KLA-provided problem statement materials, webinar resources, and third-party references are NOT redistributed in this repository and remain subject to their respective terms, licenses, and ownership.

As mandated by official i4C submission guidelines, the model's **400 restored test outputs** are provided in `results/final_test_predictions/`. Users must obtain raw input datasets through authorized competition channels.

The MIT License applies strictly to original code and documentation created by the authors.

---

## 🤝 Acknowledgements

Developed as a participant solution for the SEMICON India Hackathon 2026 KLA problem statement. Special thanks to i4C, KLA, and the SEMICON India Hackathon organizers for presenting the challenge.

---

## 📄 Citation

```bibtex
@software{SemiconRestoration2026,
  author = {SEMICON India Hackathon Team},
  title = {AI-Based Restoration of Degraded Images for Semiconductor Inspection},
  year = {2026},
  url = {https://github.com/soham0777/KLA-Semiconductor-Image-Restoration}
}
```
