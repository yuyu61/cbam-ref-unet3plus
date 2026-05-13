"""
CBAM + Ref-UNet 3+ (Yang Xu et al., Diagnostics 2023).
Inserts CBAM(64) after each decoder fusion conv, before passing features
to the next (shallower) decoder layer.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .cbam import CBAM
from .ref_unet3plus import conv_bn_relu, PRUNE_VARIANT


class CBAMRefUNet3Plus(nn.Module):
    def __init__(self, in_channels: int = 1, encoder_channels=None,
                 cat_ch: int = 64, num_classes: int = 1,
                 variant: str = PRUNE_VARIANT, cbam_r: int = 16, cbam_k: int = 7):
        super().__init__()
        if encoder_channels is None:
            encoder_channels = [64, 128, 256, 512, 1024]
        ec = encoder_channels
        self.variant = variant
        self.cat_ch = cat_ch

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
            for i in range(5)
        ])
        self.pool = nn.MaxPool2d(2)

        # ── Decoder projections (same topology as RefUNet3Plus "paper") ──
        if variant == "paper":
            self.proj_de3 = nn.ModuleList([
                conv_bn_relu(ec[3], cat_ch),
                conv_bn_relu(ec[4], cat_ch),
                conv_bn_relu(ec[1], cat_ch),
            ])
            self.proj_de2 = nn.ModuleList([
                conv_bn_relu(ec[2], cat_ch),
                conv_bn_relu(cat_ch, cat_ch),
                conv_bn_relu(ec[0], cat_ch),
            ])
            self.proj_de1 = nn.ModuleList([
                conv_bn_relu(ec[1], cat_ch),
                conv_bn_relu(cat_ch, cat_ch),
            ])
            self.proj_de0 = nn.ModuleList([
                conv_bn_relu(ec[0], cat_ch),
                conv_bn_relu(cat_ch, cat_ch),
                conv_bn_relu(cat_ch, cat_ch),
            ])
            self.fuse_de3 = conv_bn_relu(3 * cat_ch, cat_ch)
            self.fuse_de2 = conv_bn_relu(3 * cat_ch, cat_ch)
            self.fuse_de1 = conv_bn_relu(2 * cat_ch, cat_ch)
            self.fuse_de0 = conv_bn_relu(3 * cat_ch, cat_ch)
        else:
            self.proj_de3 = nn.ModuleList([
                conv_bn_relu(ec[3], cat_ch),
                conv_bn_relu(ec[0], cat_ch),
                conv_bn_relu(ec[4], cat_ch),
            ])
            self.proj_de2 = nn.ModuleList([
                conv_bn_relu(ec[2], cat_ch),
                conv_bn_relu(ec[0], cat_ch),
                conv_bn_relu(cat_ch, cat_ch),
            ])
            self.proj_de1 = nn.ModuleList([
                conv_bn_relu(ec[1], cat_ch),
                conv_bn_relu(ec[0], cat_ch),
                conv_bn_relu(cat_ch, cat_ch),
            ])
            self.proj_de0 = nn.ModuleList([
                conv_bn_relu(ec[0], cat_ch),
                conv_bn_relu(cat_ch, cat_ch),
            ])
            self.fuse_de3 = conv_bn_relu(3 * cat_ch, cat_ch)
            self.fuse_de2 = conv_bn_relu(3 * cat_ch, cat_ch)
            self.fuse_de1 = conv_bn_relu(3 * cat_ch, cat_ch)
            self.fuse_de0 = conv_bn_relu(2 * cat_ch, cat_ch)

        # CBAM after each decoder fusion (all use cat_ch=64 channels)
        self.cbam_de3 = CBAM(cat_ch, r=cbam_r, k=cbam_k)
        self.cbam_de2 = CBAM(cat_ch, r=cbam_r, k=cbam_k)
        self.cbam_de1 = CBAM(cat_ch, r=cbam_r, k=cbam_k)
        self.cbam_de0 = CBAM(cat_ch, r=cbam_r, k=cbam_k)

        self.out_conv = nn.Conv2d(cat_ch, num_classes, 1)

    # ------------------------------------------------------------------
    @staticmethod
    def _up_to(x, target):
        if x.shape[-2:] != target.shape[-2:]:
            x = F.interpolate(x, size=target.shape[-2:], mode="bilinear", align_corners=False)
        return x

    @staticmethod
    def _down_to(x, target):
        if x.shape[-2:] != target.shape[-2:]:
            ratio = x.shape[-1] // target.shape[-1]
            x = F.max_pool2d(x, ratio)
        return x

    def forward(self, x):
        enc = []
        feat = x
        for i, blk in enumerate(self.encoders):
            if i > 0:
                feat = self.pool(feat)
            feat = blk(feat)
            enc.append(feat)

        if self.variant == "paper":
            t3 = enc[3]
            de3 = self.cbam_de3(self.fuse_de3(torch.cat([
                self.proj_de3[0](enc[3]),
                self.proj_de3[1](self._up_to(enc[4], t3)),
                self.proj_de3[2](self._down_to(enc[1], t3)),
            ], dim=1)))

            t2 = enc[2]
            de2 = self.cbam_de2(self.fuse_de2(torch.cat([
                self.proj_de2[0](enc[2]),
                self.proj_de2[1](self._up_to(de3, t2)),
                self.proj_de2[2](self._down_to(enc[0], t2)),
            ], dim=1)))

            t1 = enc[1]
            de1 = self.cbam_de1(self.fuse_de1(torch.cat([
                self.proj_de1[0](enc[1]),
                self.proj_de1[1](self._up_to(de2, t1)),
            ], dim=1)))

            t0 = enc[0]
            de0 = self.cbam_de0(self.fuse_de0(torch.cat([
                self.proj_de0[0](enc[0]),
                self.proj_de0[1](self._up_to(de1, t0)),
                self.proj_de0[2](self._up_to(de2, t0)),
            ], dim=1)))

        else:
            t3 = enc[3]
            de3 = self.cbam_de3(self.fuse_de3(torch.cat([
                self.proj_de3[0](enc[3]),
                self.proj_de3[1](self._down_to(enc[0], t3)),
                self.proj_de3[2](self._up_to(enc[4], t3)),
            ], dim=1)))

            t2 = enc[2]
            de2 = self.cbam_de2(self.fuse_de2(torch.cat([
                self.proj_de2[0](enc[2]),
                self.proj_de2[1](self._down_to(enc[0], t2)),
                self.proj_de2[2](self._up_to(de3, t2)),
            ], dim=1)))

            t1 = enc[1]
            de1 = self.cbam_de1(self.fuse_de1(torch.cat([
                self.proj_de1[0](enc[1]),
                self.proj_de1[1](self._down_to(enc[0], t1)),
                self.proj_de1[2](self._up_to(de2, t1)),
            ], dim=1)))

            t0 = enc[0]
            de0 = self.cbam_de0(self.fuse_de0(torch.cat([
                self.proj_de0[0](enc[0]),
                self.proj_de0[1](self._up_to(de1, t0)),
            ], dim=1)))

        return torch.sigmoid(self.out_conv(de0))
