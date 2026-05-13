"""
Standard UNet baseline (Ronneberger et al., 2015).
5-level encoder-decoder with DoubleConv blocks and skip connections via concat.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, encoder_channels=None, num_classes: int = 1):
        super().__init__()
        if encoder_channels is None:
            encoder_channels = [64, 128, 256, 512, 1024]
        ec = encoder_channels

        # Encoder
        self.enc1 = DoubleConv(in_channels, ec[0])
        self.enc2 = DoubleConv(ec[0], ec[1])
        self.enc3 = DoubleConv(ec[1], ec[2])
        self.enc4 = DoubleConv(ec[2], ec[3])
        self.bottleneck = DoubleConv(ec[3], ec[4])

        self.pool = nn.MaxPool2d(2)

        # Decoder
        self.up4 = nn.ConvTranspose2d(ec[4], ec[3], 2, stride=2)
        self.dec4 = DoubleConv(ec[3] * 2, ec[3])

        self.up3 = nn.ConvTranspose2d(ec[3], ec[2], 2, stride=2)
        self.dec3 = DoubleConv(ec[2] * 2, ec[2])

        self.up2 = nn.ConvTranspose2d(ec[2], ec[1], 2, stride=2)
        self.dec2 = DoubleConv(ec[1] * 2, ec[1])

        self.up1 = nn.ConvTranspose2d(ec[1], ec[0], 2, stride=2)
        self.dec1 = DoubleConv(ec[0] * 2, ec[0])

        self.out_conv = nn.Conv2d(ec[0], num_classes, 1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bottleneck(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b), e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return torch.sigmoid(self.out_conv(d1))
