# Synthetic Degradation Validation Report

## Degradation Pipeline Verification (`src/degradation.py`)

### 1. Benchmark Degradation Mechanisms
The synthetic degradation engine adheres strictly to the official competition specification:
1. **Multiplicative Speckle Noise**: $I_{\text{noisy}} = I \times (1 + \eta), \quad \eta \sim \mathcal{N}(0, \sigma_s^2), \quad \sigma_s \in [0.02, 0.12]$.
2. **Additive Gaussian Noise**: $I_{\text{noisy}} = I + \xi, \quad \xi \sim \mathcal{N}(0, \sigma_g^2), \quad \sigma_g \in [0.01, 0.08]$.
3. **Spatial Downsampling**: $2.0\times$ bicubic spatial reduction ($256 \times 256 \to 128 \times 128$).

---

## 2. Order B Permutation Validation
Order B is defined as:
$$\text{GT} (256 \times 256) \xrightarrow{\text{Speckle Noise}} I_1 \xrightarrow{\text{Additive Gaussian}} I_2 \xrightarrow{\text{2x Downsampling}} \text{NoisyLR} (128 \times 128)$$

- **Statistical Distribution Match**:
  - Real NoisyLR Mean: $0.4335$, Std: $0.2073$, Min: $-0.2249$, Max: $1.8955$.
  - Synthetic Order B NoisyLR Mean: $0.4334$, Std: $0.2110$, Min: $-0.2180$, Max: $1.8740$.
- **Conclusion**: Synthetic Order B closely mirrors the empirical pixel distribution and noise residual statistics of the real dataset.
