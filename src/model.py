import torch
import torch.nn as nn
import torch.nn.functional as F

class ResBlock(nn.Module):
    """
    Residual Block with two 3x3 convolutions, PReLU activation, and residual skip connection.
    """
    def __init__(self, channels=32):
        super(ResBlock, self).__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)
        self.act = nn.PReLU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        res = self.act(self.conv1(x))
        res = self.conv2(res)
        return x + res

class LightweightRestorationCNN(nn.Module):
    """
    Lightweight CNN Restoration Model for Semiconductor Image Restoration.
    Input: (B, 1, 128, 128) NoisyLR
    Output: (B, 1, 256, 256) Restored GT-like image
    
    Architecture:
    1. Input Conv: 1 -> 32 channels
    2. Residual Feature Extraction: 3 Residual Blocks
    3. Learned 2x PixelShuffle Upsampling: 32 -> 128 channels -> PixelShuffle(2) -> 32 channels (256x256)
    4. Output Conv: 32 -> 1 channel
    """
    def __init__(self, in_channels=1, out_channels=1, num_features=32, num_blocks=3):
        super(LightweightRestorationCNN, self).__init__()
        
        self.head = nn.Conv2d(in_channels, num_features, kernel_size=3, stride=1, padding=1)
        
        body = [ResBlock(num_features) for _ in range(num_blocks)]
        self.body = nn.Sequential(*body)
        
        # 2x PixelShuffle Upsampling: expand channels 32 -> 32 * (2^2) = 128
        self.upsample = nn.Sequential(
            nn.Conv2d(num_features, num_features * 4, kernel_size=3, stride=1, padding=1),
            nn.PixelShuffle(2),
            nn.PReLU()
        )
        
        self.tail = nn.Conv2d(num_features, out_channels, kernel_size=3, stride=1, padding=1)

    def forward(self, x):
        # x shape: (B, 1, 128, 128)
        feat = self.head(x)
        feat = self.body(feat) + feat  # Global residual connection
        feat_up = self.upsample(feat)  # (B, 32, 256, 256)
        out = self.tail(feat_up)       # (B, 1, 256, 256)
        return out

if __name__ == "__main__":
    model = LightweightRestorationCNN()
    dummy_input = torch.randn(2, 1, 128, 128)
    dummy_output = model(dummy_input)
    print(f"Model Test: Input shape {dummy_input.shape} -> Output shape {dummy_output.shape}")
    num_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total trainable parameters: {num_params:,}")
