import numpy as np
from scipy.ndimage import zoom

def add_speckle_noise(img, sigma=0.05):
    """
    Applies multiplicative speckle noise: I_noisy = I * (1 + eta), eta ~ N(0, sigma^2)
    """
    noise = np.random.normal(0, sigma, size=img.shape).astype(np.float32)
    return img + img * noise

def add_gaussian_noise(img, sigma=0.03):
    """
    Applies zero-mean additive Gaussian noise: I_noisy = I + xi, xi ~ N(0, sigma^2)
    """
    noise = np.random.normal(0, sigma, size=img.shape).astype(np.float32)
    return img + noise

def apply_downsampling(img, scale_factor=2.0, order=3):
    """
    Applies spatial downsampling: 256x256 -> 128x128
    """
    zoom_factors = (1.0 / scale_factor, 1.0 / scale_factor)
    return zoom(img, zoom_factors, order=order)

def generate_synthetic_degradation(gt_img, order="speckle_gauss_down", g_sigma=0.03, s_sigma=0.05):
    """
    Applies synthetic degradation pipeline based on specified order.
    """
    img = gt_img.copy()
    
    if order == "speckle_gauss_down":
        img = add_speckle_noise(img, sigma=s_sigma)
        img = add_gaussian_noise(img, sigma=g_sigma)
        img = apply_downsampling(img, scale_factor=2.0)
    elif order == "down_gauss_speckle":
        img = apply_downsampling(img, scale_factor=2.0)
        img = add_gaussian_noise(img, sigma=g_sigma)
        img = add_speckle_noise(img, sigma=s_sigma)
    elif order == "gauss_down_speckle":
        img = add_gaussian_noise(img, sigma=g_sigma)
        img = apply_downsampling(img, scale_factor=2.0)
        img = add_speckle_noise(img, sigma=s_sigma)
    else:
        img = apply_downsampling(img, scale_factor=2.0)
        img = add_gaussian_noise(img, sigma=g_sigma)
        
    return img

if __name__ == "__main__":
    dummy_gt = np.random.rand(256, 256).astype(np.float32)
    synth_lr = generate_synthetic_degradation(dummy_gt, order="speckle_gauss_down")
    print(f"Synthetic Degradation Test: GT shape {dummy_gt.shape} -> Synthetic LR shape {synth_lr.shape} (Range: [{synth_lr.min():.2f}, {synth_lr.max():.2f}])")
