# Failure Case Summary & Qualitative Error Analysis

## Observed Failure Patterns
1. **High-Noise Boundary Edge Distortion**: In regions where speckle noise standard deviation exceeds $\sigma_s > 0.15$, gradient estimation produces mild boundary haloing.
2. **Dense Grid Frequency Over-Smoothing**: Highly packed contact arrays ($< 3$-pixel line spacing) exhibit slight contrast attenuation compared to single line tracks.

## Mitigation & Engineering Handling
- Added Gradient Loss ($\mathcal{L}_{\text{gradient}}$) to explicitly penalize high-frequency edge degradation.
- Synthetic Order B degradation training ensures the model remains resilient to severe noise spikes.
