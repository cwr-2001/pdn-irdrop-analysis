# Copyright 2022 CircuitNet. All rights reserved.
"""MAVI_TSDE: Temporal-Spatial Dual-Encoder (TSDE + TSAF).

Paper structure:
  - Spatial: stem + 5x Downsample_Res_block
  - Temporal: stem + 5x Downsample_CBMA_block
  - TSAF at stages 2 / 4 / 5
  - Decoder: 5x dual-skip upsample + output head

Built-in optimizations (v2):
  - Stable 3D CBMA via CBAM weights broadcast over time
  - Skip 1x1 compression before decoder concat (less VRAM)
  - size-aligned upsample (no manual pad drift)
  - Learnable fuse_residual_scale
  - Output head modes: residual (default) / fusion / legacy
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import constant_init, kaiming_init
from mmcv.utils.parrots_wrapper import _BatchNorm

from .mavi import (
    CBAM,
    ChannelAttention,
    SpatialAttention,
    DoubleConv2d,
    TemporalFusion,
    load_state_dict,
    _init_weights_from_pretrained,
)


def _make_divisor(value, divisor=32):
    return max(divisor, int(value + divisor / 2) // divisor * divisor)


class StemConv2d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class StemConv3d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.conv(x)


class DownsampleBlock2d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DownsampleResBlock2d(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.shortcut = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=2, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.conv2(self.conv1(x)) + self.shortcut(x))


class DownsampleBlock3d(nn.Module):
    """Lightweight 3D downsample (no CBAM). Use on early stages for faster inference."""

    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.down = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=(1, 2, 2),
                      padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.down(x)


class DownsampleCBMABlock3d(nn.Module):
    """2D CBAM on time-mean, broadcast weights to (B,C,T,H,W), then 3D downsample."""

    def __init__(self, in_ch, out_ch, reduction=16, spatial_kernel_size=7):
        super().__init__()
        self.cbam = CBAM(in_ch, reduction=reduction,
                         spatial_kernel_size=spatial_kernel_size)
        self.down = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, kernel_size=3, stride=(1, 2, 2),
                      padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        x_mean = x.mean(dim=2)
        x_att = self.cbam(x_mean)
        weight = x_att / (x_mean + 1e-6)
        return self.down(x * weight.unsqueeze(2))


class TSAF_Fusion(nn.Module):
    """ChAttn(spatial) + SpAttn(temporal) + 1x1 proj."""

    def __init__(self, channels, reduction=16, spatial_kernel_size=7):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction=reduction)
        self.spatial_attn = SpatialAttention(kernel_size=spatial_kernel_size)
        self.proj = nn.Sequential(
            nn.Conv2d(channels, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, spatial_feat, temporal_feat):
        fused = self.channel_attn(spatial_feat) + self.spatial_attn(temporal_feat)
        return self.proj(fused)


class DualSkipUp(nn.Module):
    """Upsample + compressed dual skips + DoubleConv."""

    def __init__(self, in_ch, skip_ch, out_ch, skip_compress_ratio=0.5):
        super().__init__()
        skip_c = skip_ch if skip_compress_ratio >= 1.0 else max(
            int(skip_ch * skip_compress_ratio), 16)
        self.skip_c = skip_c
        self.skip_s_proj = (
            nn.Identity() if skip_c == skip_ch else
            nn.Sequential(
                nn.Conv2d(skip_ch, skip_c, kernel_size=1, bias=False),
                nn.BatchNorm2d(skip_c),
                nn.ReLU(inplace=True),
            ))
        self.skip_t_proj = (
            nn.Identity() if skip_c == skip_ch else
            nn.Sequential(
                nn.Conv2d(skip_ch, skip_c, kernel_size=1, bias=False),
                nn.BatchNorm2d(skip_c),
                nn.ReLU(inplace=True),
            ))
        self.conv = DoubleConv2d(in_ch + 2 * skip_c, out_ch)

    def forward(self, x, skip_s, skip_t):
        x = F.interpolate(
            x, size=skip_s.shape[-2:], mode='bilinear', align_corners=True)
        skip_s = self.skip_s_proj(skip_s)
        skip_t = self.skip_t_proj(skip_t)
        return self.conv(torch.cat([skip_s, skip_t, x], dim=1))


class IRDropOutputHead(nn.Module):
    """Multi-branch IR-drop head with optional physics prior.

    output_mode:
      - legacy:  sum(x_in * logits)
      - residual (default): sum(x_in * sigmoid(logits) + logits)
      - fusion:  1x1 fuse(logits) + 0.5 * sum(x_in * sigmoid(logits))
    """

    def __init__(self, in_ch, out_channels, output_mode='residual'):
        super().__init__()
        self.out_channels = out_channels
        self.output_mode = output_mode
        self.conv = nn.Conv2d(in_ch, out_channels, kernel_size=3, padding=1)
        if output_mode == 'fusion':
            self.fuse = nn.Conv2d(out_channels, 1, kernel_size=1)

    def forward(self, x_dec, x_in):
        logits = self.conv(x_dec)
        if x_in.dim() == 4 and x_in.size(1) != self.out_channels:
            x_in = x_in[:, :self.out_channels]

        if self.output_mode == 'legacy':
            return torch.sum(x_in * logits, dim=1)

        gate = torch.sigmoid(logits)
        if self.output_mode == 'residual':
            return torch.sum(x_in * gate + logits, dim=1)

        if self.output_mode == 'fusion':
            direct = self.fuse(logits).squeeze(1)
            prior = torch.sum(x_in * gate, dim=1)
            return direct + prior

        raise ValueError(f'Unknown output_mode: {self.output_mode}')


class MAVI_TSDE(nn.Module):
    """Temporal-Spatial Dual-Encoder for IR-drop prediction."""

    NUM_STAGES = 5
    DEFAULT_FUSE_LEVELS = (2, 4, 5)

    def __init__(self,
                 in_channels=1,
                 out_channels=4,
                 spatial_channels=None,
                 base_channels=64,
                 channel_mult=(1, 2, 4, 8, 8, 8),
                 cbam_reduction=16,
                 cbam_kernel_size=7,
                 fuse_residual_scale=0.25,
                 skip_compress_ratio=0.5,
                 output_mode='residual',
                 fuse_levels=None,
                 temporal_down_cbma_from_stage=1,
                 **kwargs):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.spatial_channels = spatial_channels or out_channels
        self.output_mode = output_mode
        self.fuse_levels = tuple(fuse_levels or self.DEFAULT_FUSE_LEVELS)
        self._decoder_fuse_level = self.fuse_levels[-1]

        chs = [_make_divisor(base_channels * m) for m in channel_mult]
        if len(chs) != self.NUM_STAGES + 1:
            raise ValueError(
                f'channel_mult must have length {self.NUM_STAGES + 1}, '
                f'got {len(chs)}')

        self.spatial_stem = StemConv2d(self.spatial_channels, chs[0])
        self.temporal_stem = StemConv3d(in_channels, chs[0])

        self.spatial_downs = nn.ModuleList()
        self.temporal_downs = nn.ModuleList()
        self.temporal_fusers = nn.ModuleList([TemporalFusion(chs[0])])
        self.tsaf_layers = nn.ModuleList([None] * (self.NUM_STAGES + 1))

        for i in range(self.NUM_STAGES):
            in_ch = chs[i]
            out_ch = chs[i + 1]
            level = i + 1
            self.spatial_downs.append(DownsampleResBlock2d(in_ch, out_ch))
            if level >= int(temporal_down_cbma_from_stage):
                t_down = DownsampleCBMABlock3d(
                    in_ch, out_ch,
                    reduction=cbam_reduction,
                    spatial_kernel_size=cbam_kernel_size,
                )
            else:
                t_down = DownsampleBlock3d(in_ch, out_ch)
            self.temporal_downs.append(t_down)
            self.temporal_fusers.append(TemporalFusion(out_ch))
            if level in self.fuse_levels:
                self.tsaf_layers[level] = TSAF_Fusion(
                    out_ch,
                    reduction=cbam_reduction,
                    spatial_kernel_size=cbam_kernel_size,
                )

        self.decoder_ups = nn.ModuleList()
        for level in range(self.NUM_STAGES, 0, -1):
            self.decoder_ups.append(
                DualSkipUp(
                    chs[level], chs[level - 1], chs[level - 1],
                    skip_compress_ratio=skip_compress_ratio,
                ))

        self.out_head = IRDropOutputHead(chs[0], out_channels, output_mode=output_mode)

        if fuse_residual_scale and fuse_residual_scale > 0:
            self.fuse_scale = nn.Parameter(
                torch.tensor(float(fuse_residual_scale)))
        else:
            self.register_buffer('fuse_scale', torch.tensor(0.0))

    def _collapse_temporal(self, t_feat, fuser):
        if t_feat.dim() == 5:
            return fuser(t_feat)
        return t_feat

    def forward(self, x):
        x_in = x[:, :, :self.out_channels, :, :].squeeze(1)
        spatial_x = x[:, 0, :self.spatial_channels, :, :]
        temporal_x = x[:, :, self.spatial_channels:, :, :]

        spatial_feats = [self.spatial_stem(spatial_x)]
        temporal_feats = [self.temporal_stem(temporal_x)]
        t2d_feats = [
            self._collapse_temporal(temporal_feats[0], self.temporal_fusers[0])
        ]
        fused_feats = [None] * (self.NUM_STAGES + 1)

        for s_down, t_down in zip(self.spatial_downs, self.temporal_downs):
            spatial_feats.append(s_down(spatial_feats[-1]))
            temporal_feats.append(t_down(temporal_feats[-1]))
            level = len(spatial_feats) - 1
            t2d_feats.append(
                self._collapse_temporal(
                    temporal_feats[-1], self.temporal_fusers[level]))
            tsaf = self.tsaf_layers[level]
            if tsaf is not None:
                fused_feats[level] = tsaf(spatial_feats[-1], t2d_feats[-1])

        x_dec = fused_feats[self._decoder_fuse_level]
        if x_dec is None:
            x_dec = spatial_feats[-1] + t2d_feats[-1]

        fuse_scale = self.fuse_scale
        for up_idx, level in enumerate(range(self.NUM_STAGES, 0, -1)):
            skip_t = t2d_feats[level - 1]
            x_dec = self.decoder_ups[up_idx](
                x_dec, spatial_feats[level - 1], skip_t)
            fused = fused_feats[level - 1]
            if fused is not None:
                x_dec = x_dec + fuse_scale * F.interpolate(
                    fused,
                    size=x_dec.shape[2:],
                    mode='bilinear',
                    align_corners=True,
                )

        return self.out_head(x_dec, x_in)

    def init_weights(self, pretrained=None, strict=True, **kwargs):
        if _init_weights_from_pretrained(self, pretrained, strict):
            return
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d, nn.GroupNorm)):
                constant_init(m.weight, 1)
                constant_init(m.bias, 0)
            elif isinstance(m, (nn.Conv2d, nn.Conv3d)):
                kaiming_init(m)
            elif isinstance(m, _BatchNorm):
                constant_init(m, 1)
