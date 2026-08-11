import numpy as np
from skimage.metrics import structural_similarity as skimage_ssim

def compute_l1_loss(gt, pred):
    """
    Computes Mean Absolute Error (L1 Loss).
    """
    return float(np.mean(np.abs(gt - pred)))

def compute_ssim_loss(gt, pred, data_range=1.0):
    """
    Computes SSIM Loss: 1.0 - SSIM(gt, pred)
    """
    pred_clipped = np.clip(pred, 0.0, data_range)
    ssim_val = skimage_ssim(gt, pred_clipped, data_range=data_range)
    return float(1.0 - ssim_val)

def compute_gradient_loss(gt, pred):
    """
    Computes Horizontal and Vertical Image Gradient Consistency Loss.
    Encourages sharp edges on high-density semiconductor track patterns.
    """
    gt_dx = np.diff(gt, axis=1, prepend=gt[:, :1])
    gt_dy = np.diff(gt, axis=0, prepend=gt[:1, :])
    
    pred_dx = np.diff(pred, axis=1, prepend=pred[:, :1])
    pred_dy = np.diff(pred, axis=0, prepend=pred[:1, :])
    
    loss_dx = np.mean(np.abs(gt_dx - pred_dx))
    loss_dy = np.mean(np.abs(gt_dy - pred_dy))
    return float(0.5 * (loss_dx + loss_dy))

def compute_composite_loss(gt, pred, lambda_l1=1.0, lambda_ssim=0.2, lambda_grad=0.1):
    """
    Computes composite loss combining L1, SSIM loss, and Gradient/Edge consistency loss.
    """
    l1 = compute_l1_loss(gt, pred)
    l_ssim = compute_ssim_loss(gt, pred)
    l_grad = compute_gradient_loss(gt, pred)
    
    total_loss = lambda_l1 * l1 + lambda_ssim * l_ssim + lambda_grad * l_grad
    return {
        "total_loss": float(total_loss),
        "l1_loss": float(l1),
        "ssim_loss": float(l_ssim),
        "grad_loss": float(l_grad)
    }

if __name__ == "__main__":
    gt_dummy = np.random.rand(256, 256).astype(np.float32)
    pred_dummy = gt_dummy + np.random.normal(0, 0.05, gt_dummy.shape).astype(np.float32)
    loss_dict = compute_composite_loss(gt_dummy, pred_dummy)
    print("Composite Loss Test:", loss_dict)
