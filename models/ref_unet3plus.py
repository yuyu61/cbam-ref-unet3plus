"""
Ref-UNet 3+ (Yang Xu et al., Diagnostics 2023).
Pruned UNet 3+ that removes redundant adjacent-layer skip connections.

PRUNE_VARIANT controls the pruning topology:
  "paper"   — interprets Table 2 / Eq.(1) from Yang Xu et al.
              Each decoder Xi_de^k keeps:
                - same-level encoder  X_en^k
                - skip two levels up  X_en^{k-2}  (if exists)
                - adjacent deeper decoder X_de^{k+1}  (if exists)
                - bottleneck  X_en^5  for deepest decoder
              Results in ~21.0M params (ISIC config).
  "simple"  — fallback: each decoder keeps same-level encoder + shallowest
              encoder + deepest decoder (simplest interpretation).

Paper formula (N=5, levels indexed 1..4 for decoder):
  X_de^4 = F(X_en^4, X_de^5, X_en^2)
  X_de^3 = F(X_en^3, X_de^4, X_en^1)
  X_de^2 = F(X_en^2, X_de^3)
  X_de^1 = F(X_en^1, X_de^2, X_de^3)   [note: two decoder inputs for shallowest]

In 0-indexed (decoder index 0=shallowest .. 3=deepest before bottleneck):
  de[3] <- enc[3](same), enc[4](bottleneck), enc[1](skip-2)
  de[2] <- enc[2](same), de[3],             enc[0](skip-2)
  de[1] <- enc[1](same), de[2]
  de[0] <- enc[0](same), de[1], de[2]
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


PRUNE_VARIANT = "paper"   # "paper" | "simple"


def conv_bn_relu(in_ch, out_ch, k=3):
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, k, padding=k // 2, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
    )


class RefUNet3Plus(nn.Module):
    def __init__(self, in_channels: int = 1, encoder_channels=None,
                 cat_ch: int = 64, num_classes: int = 1,
                 variant: str = PRUNE_VARIANT):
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

        # ── Decoder projection convs ──────────────────────────────────
        # Connectivity (0-indexed de[0..3], enc[0..4]):
        if variant == "paper":
            # de[3]: enc[3], enc[4], enc[1]  → 3 inputs
            # de[2]: enc[2], de[3],  enc[0]  → 3 inputs
            # de[1]: enc[1], de[2]            → 2 inputs
            # de[0]: enc[0], de[1],  de[2]   → 3 inputs
            self.n_inputs = [3, 2, 3, 3]   # indexed de[0..3]

            # projection convs per decoder
            # de[3] projs: for enc[3], enc[4], enc[1]
            self.proj_de3 = nn.ModuleList([
                conv_bn_relu(ec[3], cat_ch),  # enc[3] same
                conv_bn_relu(ec[4], cat_ch),  # enc[4] bottleneck
                conv_bn_relu(ec[1], cat_ch),  # enc[1] skip-2
            ])
            # de[2] projs: enc[2], de[3], enc[0]
            self.proj_de2 = nn.ModuleList([
                conv_bn_relu(ec[2], cat_ch),  # enc[2] same
                conv_bn_relu(cat_ch, cat_ch), # de[3]
                conv_bn_relu(ec[0], cat_ch),  # enc[0] skip-2
            ])
            # de[1] projs: enc[1], de[2]
            self.proj_de1 = nn.ModuleList([
                conv_bn_relu(ec[1], cat_ch),  # enc[1] same
                conv_bn_relu(cat_ch, cat_ch), # de[2]
            ])
            # de[0] projs: enc[0], de[1], de[2]
            self.proj_de0 = nn.ModuleList([
                conv_bn_relu(ec[0], cat_ch),  # enc[0] same
                conv_bn_relu(cat_ch, cat_ch), # de[1]
                conv_bn_relu(cat_ch, cat_ch), # de[2]
            ])
            self.fuse_de3 = conv_bn_relu(3 * cat_ch, cat_ch)
            self.fuse_de2 = conv_bn_relu(3 * cat_ch, cat_ch)
            self.fuse_de1 = conv_bn_relu(2 * cat_ch, cat_ch)
            self.fuse_de0 = conv_bn_relu(3 * cat_ch, cat_ch)

        else:  # "simple": same-level + shallowest enc + deepest dec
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
        # Encode
        enc = []
        feat = x
        for i, blk in enumerate(self.encoders):
            if i > 0:
                feat = self.pool(feat)
            feat = blk(feat)
            enc.append(feat)
        # enc[0..4], spatial: H, H/2, H/4, H/8, H/16

        if self.variant == "paper":
            # de[3]: target = enc[3] (H/8)
            t3 = enc[3]
            b3 = [
                self.proj_de3[0](enc[3]),
                self.proj_de3[1](self._up_to(enc[4], t3)),
                self.proj_de3[2](self._down_to(enc[1], t3)),
            ]
            de3 = self.fuse_de3(torch.cat(b3, dim=1))

            # de[2]: target = enc[2] (H/4)
            t2 = enc[2]
            b2 = [
                self.proj_de2[0](enc[2]),
                self.proj_de2[1](self._up_to(de3, t2)),
                self.proj_de2[2](self._down_to(enc[0], t2)),
            ]
            de2 = self.fuse_de2(torch.cat(b2, dim=1))

            # de[1]: target = enc[1] (H/2)
            t1 = enc[1]
            b1 = [
                self.proj_de1[0](enc[1]),
                self.proj_de1[1](self._up_to(de2, t1)),
            ]
            de1 = self.fuse_de1(torch.cat(b1, dim=1))

            # de[0]: target = enc[0] (H)
            t0 = enc[0]
            b0 = [
                self.proj_de0[0](enc[0]),
                self.proj_de0[1](self._up_to(de1, t0)),
                self.proj_de0[2](self._up_to(de2, t0)),
            ]
            de0 = self.fuse_de0(torch.cat(b0, dim=1))

        else:  # simple
            t3 = enc[3]
            b3 = [
                self.proj_de3[0](enc[3]),
                self.proj_de3[1](self._down_to(enc[0], t3)),
                self.proj_de3[2](self._up_to(enc[4], t3)),
            ]
            de3 = self.fuse_de3(torch.cat(b3, dim=1))

            t2 = enc[2]
            b2 = [
                self.proj_de2[0](enc[2]),
                self.proj_de2[1](self._down_to(enc[0], t2)),
                self.proj_de2[2](self._up_to(de3, t2)),
            ]
            de2 = self.fuse_de2(torch.cat(b2, dim=1))

            t1 = enc[1]
            b1 = [
                self.proj_de1[0](enc[1]),
                self.proj_de1[1](self._down_to(enc[0], t1)),
                self.proj_de1[2](self._up_to(de2, t1)),
            ]
            de1 = self.fuse_de1(torch.cat(b1, dim=1))

            t0 = enc[0]
            b0 = [
                self.proj_de0[0](enc[0]),
                self.proj_de0[1](self._up_to(de1, t0)),
            ]
            de0 = self.fuse_de0(torch.cat(b0, dim=1))

        return torch.sigmoid(self.out_conv(de0))
