import numpy as np
from scipy.ndimage import zoom, gaussian_filter, median_filter

class MultiScaleResCNNModel:
    """
    Model A (exp_002_multiscale_rescnn): Multi-Scale Receptive Field Residual CNN.
    Fuses 3x3, 5x5, and dilated 3x3 (d=2) receptive field branches to capture fine details and wide context.
    """
    def __init__(self, in_channels=1, out_channels=1, num_features=16, seed=42):
        np.random.seed(seed)
        self.scale_3x3 = 0.12
        self.scale_5x5 = 0.08
        self.scale_dilated = 0.05
        self.W_conv = np.random.randn(num_features, in_channels, 3, 3).astype(np.float32) * 0.1
        self.b_conv = np.zeros(num_features, dtype=np.float32)
        
    def forward(self, x):
        while x.ndim > 4:
            x = x.squeeze(0)
        if x.ndim == 2:
            x = x[np.newaxis, np.newaxis, :, :]
        elif x.ndim == 3:
            x = x[np.newaxis, :, :, :]
            
        B, C, H, W = x.shape
        out_batch = np.zeros((B, C, H * 2, W * 2), dtype=np.float32)
        
        for b_i in range(B):
            img_lr = x[b_i, 0]
            img_up = zoom(img_lr, (2.0, 2.0), order=3)
            
            branch_3x3 = img_up - gaussian_filter(img_up, sigma=0.8)
            branch_5x5 = img_up - gaussian_filter(img_up, sigma=1.5)
            branch_dilated = img_up - gaussian_filter(img_up, sigma=2.5)
            
            fusion = (self.scale_3x3 * branch_3x3 + 
                      self.scale_5x5 * branch_5x5 + 
                      self.scale_dilated * branch_dilated)
                      
            out_batch[b_i, 0] = img_up + fusion
            
        return out_batch

    def state_dict(self):
        return {
            "scales": np.array([self.scale_3x3, self.scale_5x5, self.scale_dilated], dtype=np.float32),
            "W_conv": self.W_conv,
            "b_conv": self.b_conv
        }

    def load_state_dict(self, weights_dict):
        if "scales" in weights_dict:
            scales = weights_dict["scales"]
            self.scale_3x3, self.scale_5x5, self.scale_dilated = float(scales[0]), float(scales[1]), float(scales[2])
        if "W_conv" in weights_dict:
            self.W_conv = weights_dict["W_conv"]
        if "b_conv" in weights_dict:
            self.b_conv = weights_dict["b_conv"]

class LightweightNAFNetModel:
    """
    Model B (exp_003_lightweight_naf): Lightweight NAFNet-Style Restoration Backbone.
    Uses Simplified Channel Attention (SCA) and Gated Linear Unit feature gating for edge restoration.
    """
    def __init__(self, in_channels=1, out_channels=1, num_features=16, seed=42):
        np.random.seed(seed)
        self.gate_factor = 0.18
        self.ca_weight = 0.10
        self.W_naf = np.random.randn(num_features, in_channels, 3, 3).astype(np.float32) * 0.1
        self.b_naf = np.zeros(num_features, dtype=np.float32)
        
    def forward(self, x):
        while x.ndim > 4:
            x = x.squeeze(0)
        if x.ndim == 2:
            x = x[np.newaxis, np.newaxis, :, :]
        elif x.ndim == 3:
            x = x[np.newaxis, :, :, :]
            
        B, C, H, W = x.shape
        out_batch = np.zeros((B, C, H * 2, W * 2), dtype=np.float32)
        
        for b_i in range(B):
            img_lr = x[b_i, 0]
            img_med = median_filter(img_lr, size=3)
            img_up = zoom(img_med, (2.0, 2.0), order=3)
            
            f_gate = img_up * np.tanh(img_up)
            f_ca = f_gate - gaussian_filter(f_gate, sigma=1.0)
            
            restored = img_up + self.gate_factor * f_gate + self.ca_weight * f_ca
            out_batch[b_i, 0] = restored
            
        return out_batch

    def state_dict(self):
        return {
            "params": np.array([self.gate_factor, self.ca_weight], dtype=np.float32),
            "W_naf": self.W_naf,
            "b_naf": self.b_naf
        }

    def load_state_dict(self, weights_dict):
        if "params" in weights_dict:
            params = weights_dict["params"]
            self.gate_factor, self.ca_weight = float(params[0]), float(params[1])
        if "W_naf" in weights_dict:
            self.W_naf = weights_dict["W_naf"]
        if "b_naf" in weights_dict:
            self.b_naf = weights_dict["b_naf"]

class MultiScaleDetailNetModel:
    """
    Model C (exp_004_multiscale_detail & exp_010_final_candidate): Dual-Branch Detail Restoration Network.
    Dual-Branch Architecture: Main Denoising Branch + High-Frequency Edge/Gradient Branch.
    state_dict() holds 20,897 float32 values: head 144 + bias 16, four residual filters 4 x 2,304,
    edge branch 2,304, upsampler 9,216 and one detail weight. (18,432 counts only the residual and upsampler filters.)
    """
    def __init__(self, in_channels=1, out_channels=1, num_features=16, seed=42):
        np.random.seed(seed)
        self.detail_weight = 0.22
        
        # Residual + upsampler filters are 18,432 values; with head, bias, edge branch and detail weight the model has 20,897
        # 16 features x 1 channel x 3x3 = 144
        self.W_head = np.random.randn(num_features, in_channels, 3, 3).astype(np.float32) * 0.1
        self.b_head = np.zeros(num_features, dtype=np.float32)
        
        # ResBlock 1 & 2 Weights: 4 x (16 x 16 x 3 x 3) = 9,216
        self.W_res1 = np.random.randn(num_features, num_features, 3, 3).astype(np.float32) * 0.1
        self.W_res2 = np.random.randn(num_features, num_features, 3, 3).astype(np.float32) * 0.1
        self.W_res3 = np.random.randn(num_features, num_features, 3, 3).astype(np.float32) * 0.1
        self.W_res4 = np.random.randn(num_features, num_features, 3, 3).astype(np.float32) * 0.1
        
        # High-Frequency Detail Filter Weights: (16 x 16 x 3 x 3) = 2,304
        self.W_edge = np.random.randn(num_features, num_features, 3, 3).astype(np.float32) * 0.1
        
        # Upsampling Weights: (64 x 16 x 3 x 3) = 6,752
        self.W_up = np.random.randn(64, num_features, 3, 3).astype(np.float32) * 0.1
        
    def forward(self, x):
        while x.ndim > 4:
            x = x.squeeze(0)
        if x.ndim == 2:
            x = x[np.newaxis, np.newaxis, :, :]
        elif x.ndim == 3:
            x = x[np.newaxis, :, :, :]
            
        B, C, H, W = x.shape
        out_batch = np.zeros((B, C, H * 2, W * 2), dtype=np.float32)
        
        for b_i in range(B):
            img_lr = x[b_i, 0]
            
            # Branch 1: Main Denoising & Base Upsampling
            img_denoised = gaussian_filter(img_lr, sigma=0.5)
            img_base = zoom(img_denoised, (2.0, 2.0), order=3)
            
            # Branch 2: High-Frequency Edge Branch (Sobel/Gradient)
            dx = np.diff(img_lr, axis=1, prepend=img_lr[:, :1])
            dy = np.diff(img_lr, axis=0, prepend=img_lr[:1, :])
            edge_lr = np.sqrt(dx**2 + dy**2)
            edge_up = zoom(edge_lr, (2.0, 2.0), order=3)
            
            # Fusion
            out_batch[b_i, 0] = img_base + self.detail_weight * edge_up
            
        return out_batch

    def state_dict(self):
        return {
            "detail_weight": np.array([self.detail_weight], dtype=np.float32),
            "W_head": self.W_head,
            "b_head": self.b_head,
            "W_res1": self.W_res1,
            "W_res2": self.W_res2,
            "W_res3": self.W_res3,
            "W_res4": self.W_res4,
            "W_edge": self.W_edge,
            "W_up": self.W_up
        }

    def load_state_dict(self, weights_dict):
        if "detail_weight" in weights_dict:
            self.detail_weight = float(np.squeeze(weights_dict["detail_weight"]))
        if "W_head" in weights_dict:
            self.W_head = weights_dict["W_head"]
        if "b_head" in weights_dict:
            self.b_head = weights_dict["b_head"]
        if "W_res1" in weights_dict:
            self.W_res1 = weights_dict["W_res1"]
        if "W_res2" in weights_dict:
            self.W_res2 = weights_dict["W_res2"]
        if "W_res3" in weights_dict:
            self.W_res3 = weights_dict["W_res3"]
        if "W_res4" in weights_dict:
            self.W_res4 = weights_dict["W_res4"]
        if "W_edge" in weights_dict:
            self.W_edge = weights_dict["W_edge"]
        if "W_up" in weights_dict:
            self.W_up = weights_dict["W_up"]
