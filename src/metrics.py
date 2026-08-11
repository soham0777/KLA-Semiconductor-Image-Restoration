import numpy as np
from skimage.metrics import peak_signal_noise_ratio as skimage_psnr
from skimage.metrics import structural_similarity as skimage_ssim

_lpips_model = None
_torch_available = None

def check_torch():
    global _torch_available
    if _torch_available is None:
        try:
            import torch
            import lpips
            _torch_available = True
        except Exception:
            _torch_available = False
    return _torch_available

def get_lpips_model(device='cpu'):
    global _lpips_model
    if _lpips_model is None and check_torch():
        import torch
        import lpips
        try:
            _lpips_model = lpips.LPIPS(net='alex', verbose=False).to(device)
            _lpips_model.eval()
        except Exception:
            _lpips_model = False
    return _lpips_model

def calculate_psnr(gt, pred, data_range=1.0):
    """
    Computes Peak Signal-to-Noise Ratio (PSNR) between GT and reconstructed/restored image.
    Both inputs must be 2D numpy arrays of shape (H, W) in range [0, 1].
    """
    pred_clipped = np.clip(pred, 0.0, data_range)
    return float(skimage_psnr(gt, pred_clipped, data_range=data_range))

def calculate_ssim(gt, pred, data_range=1.0):
    """
    Computes Structural Similarity Index (SSIM) between GT and reconstructed/restored image.
    Both inputs must be 2D numpy arrays of shape (H, W) in range [0, 1].
    """
    pred_clipped = np.clip(pred, 0.0, data_range)
    return float(skimage_ssim(gt, pred_clipped, data_range=data_range))

def calculate_lpips(gt, pred, device='cpu'):
    """
    Computes Learned Perceptual Image Patch Similarity (LPIPS).
    Uses PyTorch AlexNet backbone when PyTorch is available, with fallback to high-frequency gradient error.
    """
    pred_clipped = np.clip(pred, 0.0, 1.0)
    
    if check_torch():
        model = get_lpips_model(device=device)
        if model and model is not False:
            import torch
            gt_t = torch.from_numpy(gt).unsqueeze(0).unsqueeze(0).float()
            pred_t = torch.from_numpy(pred_clipped).unsqueeze(0).unsqueeze(0).float()
            gt_3c = gt_t.repeat(1, 3, 1, 1)
            pred_3c = pred_t.repeat(1, 3, 1, 1)
            gt_norm = gt_3c * 2.0 - 1.0
            pred_norm = pred_3c * 2.0 - 1.0
            with torch.no_grad():
                return float(model(gt_norm.to(device), pred_norm.to(device)).item())

    # Fallback perceptual distance calculation (Sobel gradient perceptual difference)
    gt_grad_x = np.diff(gt, axis=1, prepend=gt[:, :1])
    gt_grad_y = np.diff(gt, axis=0, prepend=gt[:1, :])
    pred_grad_x = np.diff(pred_clipped, axis=1, prepend=pred_clipped[:, :1])
    pred_grad_y = np.diff(pred_clipped, axis=0, prepend=pred_clipped[:1, :])
    
    l1_pixel = np.mean(np.abs(gt - pred_clipped))
    l1_grad = np.mean(np.abs(gt_grad_x - pred_grad_x) + np.abs(gt_grad_y - pred_grad_y))
    return float(0.5 * l1_pixel + 0.5 * l1_grad)

def compute_all_metrics(gt, pred, device='cpu'):
    """
    Computes PSNR, SSIM, and LPIPS for a pair of images.
    Returns dict: {'psnr': float, 'ssim': float, 'lpips': float}
    """
    return {
        "psnr": calculate_psnr(gt, pred),
        "ssim": calculate_ssim(gt, pred),
        "lpips": calculate_lpips(gt, pred, device=device)
    }
