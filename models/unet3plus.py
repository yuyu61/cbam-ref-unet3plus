"""
UNet 3+ (Huang et al., 2020) — full-scale skip connections.
Every decoder node receives features from ALL encoder nodes and ALL deeper
decoder nodes, each projected to `cat_ch` channels before concat.

Indexing (0-based): enc[0]=shallow, enc[N-1]=bottleneck.
Decoder index i: same spatial resolution as enc[i].
  j < i  → enc[j] (higher res, must downsample)
  j == i → enc[i] (same res)
  j > i, j < N-1 → de[j] (deeper decoder, must upsample)
  j == N-1 → enc[N-1] bottleneck (must upsample)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn_relu(in_ch, out_ch, k=3):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class UNet3Plus(nn.Module):
    def __init__(self, in_channels: int = 1, encoder_channels=None,
                 cat_ch: int = 64, num_classes: int = 1):
        super().__init__()
        if encoder_channels is None:
            encoder_channels = [64, 128, 256, 512, 1024]
        ec = encoder_channels
        N = len(ec)    # 5
        self.N = N
        self.cat_ch = cat_ch
        self.ec = ec

        # ── Encoder ──────────────────────────────────────────────────
        def enc_block(in_c, out_c):
            return nn.Sequential(
                nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
                nn.BatchNorm2d(out_c),
                nn.ReLU(inplace=True),
            )

        self.encoders = nn.ModuleList([
            enc_block(in_channels if i == 0 else ec[i - 1], ec[i])
            for i in range(N)
        ])
        self.pool = nn.MaxPool2d(2)

        # ── Decoder projection convs ──────────────────────────────────
        # For decoder i, branch j:
        #   source channels = ec[j] if j is encoder, cat_ch if j is decoder
        self.de_proj = nn.ModuleList()
        for i in range(N - 1):
            projs = nn.ModuleList()
            for j in range(N):
                # j < i: encoder shallower → ec[j]
                # j == i: same-level encoder → ec[i]
                # j > i, j < N-1: deeper decoder → cat_ch
                # j == N-1: bottleneck encoder → ec[N-1]
                if j < N - 1 and j > i:
                    src_ch = cat_ch   # decoder output
                else:
                    src_ch = ec[j]   # encoder output
                projs.append(conv_bn_relu(src_ch, cat_ch))
            self.de_proj.append(projs)

        # Fusion conv after concat (N * cat_ch → cat_ch)
        self.de_fuse = nn.ModuleList([
            conv_bn_relu(N * cat_ch, cat_ch) for _ in range(N - 1)
        ])

        self.out_conv = nn.Conv2d(cat_ch, num_classes, 1)

    # ------------------------------------------------------------------
    @staticmethod
    def _resize_to(x, target):
        if x.shape[-2:] != target.shape[-2:]:
            x = F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)
        return x

    def forward(self, x):
        N, ec, cat_ch = self.N, self.ec, self.cat_ch

        # Encode
        enc = []
        feat = x
        for i, blk in enumerate(self.encoders):
            if i > 0:
                feat = self.pool(feat)
            feat = blk(feat)
            enc.append(feat)
        # enc[0..N-1]: resolutions H, H/2, H/4, H/8, H/16

        # Decode deepest → shallowest
        de = [None] * (N - 1)

        for i in reversed(range(N - 1)):
            target = enc[i]   # target spatial size
            branches = []

            for j in range(N):
                if j < i:
                    # Shallower encoder: downsample to target
                    ratio = 2 ** (i - j)
                    feat_j = F.max_pool2d(enc[j], kernel_size=ratio, stride=ratio)
                elif j == i:
                    feat_j = enc[j]
                elif j == N - 1:
                    # Bottleneck encoder: upsample to target
                    feat_j = self._resize_to(enc[j], target)
                else:
                    # Deeper decoder (already computed): upsample to target
                    feat_j = self._resize_to(de[j], target)

                branches.append(self.de_proj[i][j](feat_j))

            cat = torch.cat(branches, dim=1)   # (B, N*cat_ch, H_i, W_i)
            de[i] = self.de_fuse[i](cat)        # (B, cat_ch, H_i, W_i)

        return torch.sigmoid(self.out_conv(de[0]))
