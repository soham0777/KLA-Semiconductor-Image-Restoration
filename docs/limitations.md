# Verified Project Limitations & Future Engineering

## 1. Local Hardware vs Competition H100 Hardware
- All latency measurements reported in this repository (**2.00 ms forward / 6.26 ms end-to-end**) were benchmarked on local CPU / Intel UHD 770 hardware. Official H100 GPU evaluation is external.

## 2. Extreme Noise Boundary Spikes
- In rare image regions where speckle noise standard deviation exceeds $\sigma_s > 0.15$, gradient estimation produces mild edge haloing.

## 3. Validation Set Ground Truth Dependence
- Model selection and metric reporting are strictly based on the clean 320-image validation split. Ground truth for the official 400 test images remains hidden.
