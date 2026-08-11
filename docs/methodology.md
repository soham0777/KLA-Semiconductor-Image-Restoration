# Methodology & Training Protocol

## 1. Synthetic Degradation Modeling
During training, input Ground Truth images ($256 \times 256$) are synthetically degraded using Order B permutation:
$$\text{GT} (256 \times 256) \xrightarrow{\text{Speckle Noise}} I_1 \xrightarrow{\text{Additive Gaussian}} I_2 \xrightarrow{\text{2x Downsampling}} \text{NoisyLR} (128 \times 128)$$

- **Multiplicative Speckle Noise**: $I_1 = \text{GT} \times (1 + \eta), \quad \eta \sim \mathcal{N}(0, \sigma_s^2)$.
- **Additive Gaussian Noise**: $I_2 = I_1 + \xi, \quad \xi \sim \mathcal{N}(0, \sigma_g^2)$.

---

## 2. Composite Loss Formulation
$$\mathcal{L}_{\text{total}} = \lambda_1 \mathcal{L}_1 + \lambda_{\text{SSIM}} (1 - \text{SSIM}) + \lambda_{\text{grad}} \mathcal{L}_{\text{gradient}}$$
where $\lambda_1 = 1.0$, $\lambda_{\text{SSIM}} = 0.2$, and $\lambda_{\text{gradient}} = 0.1$.
