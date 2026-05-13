"""
CBAM: Convolutional Block Attention Module
Woo et al., ECCV 2018. https://arxiv.org/abs/1807.06521

Implementation follows the original paper exactly:
  F'  = M_c(F) ⊗ F          (channel attention, Eq.1)
  F'' = M_s(F') ⊗ F'        (spatial attention, Eq.2)

Channel attention M_c (Eq.3):
  M_c(F) = σ( MLP(AvgPool(F)) + MLP(MaxPool(F)) )
  Shared MLP: FC(C → C/r) → ReLU → FC(C/r → C)

Spatial attention M_s (Eq.4):
  M_s(F) = σ( f^{7×7}( [AvgPool_ch(F); MaxPool_ch(F)] ) )
  f^{7×7}: Conv2d(2→1, kernel=7, pad=3)
"""

import torch
import torch.nn as nn


class ChannelAttention(nn.Module):
    """
    Channel attention from CBAM.
    reduction r=16 by default (original paper Table 1, best result).
    Clamps hidden size to at least 2 to handle narrow feature maps
    (e.g. Lung encoder stage 1 with in_ch=8).
    """

    def __init__(self, in_ch: int, r: int = 16):
        super().__init__()
        hidden = max(2, in_ch // r)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        # shared MLP implemented as 1×1 conv for convenience
        self.mlp = nn.Sequential(
            nn.Conv2d(in_ch, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, in_ch, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W)
        avg_out = self.mlp(self.avg_pool(x))   # (B, C, 1, 1)
        max_out = self.mlp(self.max_pool(x))   # (B, C, 1, 1)
        return self.sigmoid(avg_out + max_out)  # M_c: (B, C, 1, 1)


class SpatialAttention(nn.Module):
    """
    Spatial attention from CBAM.
    kernel k=7 is the default (original paper Table 2, best result).
    """

    def __init__(self, k: int = 7):
        super().__init__()
        assert k in (3, 7), "Kernel size must be 3 or 7"
        padding = (k - 1) // 2
        self.conv = nn.Conv2d(2, 1, kernel_size=k, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Channel-wise average and max pooling along C dim
        avg_out = x.mean(dim=1, keepdim=True)          # (B, 1, H, W)
        max_out = x.max(dim=1, keepdim=True).values    # (B, 1, H, W)
        cat = torch.cat([avg_out, max_out], dim=1)     # (B, 2, H, W)
        return self.sigmoid(self.conv(cat))             # M_s: (B, 1, H, W)


class CBAM(nn.Module):
    """
    Full CBAM block: channel attention → spatial attention.
    Output shape identical to input shape.

    Args:
        in_ch: number of input channels C
        r:     channel reduction ratio (default 16, original paper)
        k:     spatial attention kernel size (default 7, original paper)
    """

    def __init__(self, in_ch: int, r: int = 16, k: int = 7):
        super().__init__()
        self.ca = ChannelAttention(in_ch, r)
        self.sa = SpatialAttention(k)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.ca(x) * x   # F' = M_c(F) ⊗ F
        x = self.sa(x) * x   # F'' = M_s(F') ⊗ F'
        return x
