# Copyright 2022 CircuitNet. All rights reserved.

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from mmcv.cnn import constant_init, kaiming_init
from mmcv.utils.parrots_wrapper import _BatchNorm

def load_state_dict(module, state_dict, strict=False, logger=None):
    unexpected_keys = []
    all_missing_keys = []
    err_msg = []

    metadata = getattr(state_dict, '_metadata', None)
    state_dict = state_dict.copy()
    if metadata is not None:
        state_dict._metadata = metadata

    def load(module, prefix=''):
        local_metadata = {} if metadata is None else metadata.get(
            prefix[:-1], {})
        module._load_from_state_dict(state_dict, prefix, local_metadata, True,
                                     all_missing_keys, unexpected_keys,
                                     err_msg)
        for name, child in module._modules.items():
            if child is not None:
                load(child, prefix + name + '.')

    load(module)
    load = None

    missing_keys = [
        key for key in all_missing_keys if 'num_batches_tracked' not in key
    ]

    if unexpected_keys:
        err_msg.append('unexpected key in source '
                       f'state_dict: {", ".join(unexpected_keys)}\n')
    if missing_keys:
        err_msg.append(
            f'missing keys in source state_dict: {", ".join(missing_keys)}\n')

    if len(err_msg) > 0:
        err_msg.insert(
            0, 'The model and loaded state dict do not match exactly\n')
        err_msg = '\n'.join(err_msg)
        if strict:
            raise RuntimeError(err_msg)
        elif logger is not None:
            logger.warning(err_msg)
        else:
            print(err_msg)
    return missing_keys


def _init_weights_from_pretrained(module, pretrained, strict=True):
    """Load pretrained checkpoint into *module*, or return False to trigger fresh init."""
    if isinstance(pretrained, str):
        weight = torch.load(pretrained, map_location='cpu')['state_dict']
        load_state_dict(module, OrderedDict(weight), strict=strict, logger=None)
        return True
    elif pretrained is None:
        return False
    raise TypeError(f'"pretrained" must be a str or None. But received {type(pretrained)}.')


class DoubleConv3d(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv3d(in_channels, mid_channels, kernel_size=3, padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv3d(mid_channels, out_channels, kernel_size=3, padding=(0, 1, 1), bias=False),
            nn.BatchNorm3d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)


class DoubleConv2d(nn.Module):
    def __init__(self, in_channels, out_channels, mid_channels=None):
        super().__init__()
        if not mid_channels:
            mid_channels = out_channels
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, mid_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)



class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool3d((1, 2, 2), stride=(1, 2, 2)),
            DoubleConv3d(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Down2d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv2d(in_channels, out_channels)
        )

    def forward(self, x):
        return self.maxpool_conv(x)


class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
            self.conv = DoubleConv2d(in_channels, out_channels, in_channels // 2)
        else:
            self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv2d(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size()[2] - x1.size()[2]
        diffX = x2.size()[3] - x1.size()[3]

        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(OutConv, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        hidden = max(channels // reduction, 1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, hidden, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.mlp(self.avg_pool(x))
        max_out = self.mlp(self.max_pool(x))
        attn = self.sigmoid(avg_out + max_out)
        return x * attn


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        padding = 3 if kernel_size == 7 else 1
        self.conv = nn.Conv2d(2, 1, kernel_size=kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        attn = self.sigmoid(self.conv(torch.cat([avg_out, max_out], dim=1)))
        return x * attn


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16, spatial_kernel_size=7):
        super().__init__()
        self.channel_attn = ChannelAttention(channels, reduction=reduction)
        self.spatial_attn = SpatialAttention(kernel_size=spatial_kernel_size)

    def forward(self, x):
        x = self.channel_attn(x)
        x = self.spatial_attn(x)
        return x


class TSAF(nn.Module):
    def __init__(self, channels, reduction=16, spatial_kernel_size=7):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.refine = CBAM(channels, reduction=reduction, spatial_kernel_size=spatial_kernel_size)

    def forward(self, spatial_feat, temporal_feat):
        gate = self.gate(torch.cat([spatial_feat, temporal_feat], dim=1))
        fused = spatial_feat * (1 - gate) + temporal_feat * gate
        return self.refine(fused)


class TemporalFusion(nn.Module):
    """Collapse (B, C, T, H, W) -> (B, C, H, W) with lightweight temporal attention.

    Spatial global average per frame, then Conv1d over T and softmax weighting.
    Preserves sharp temporal peaks better than mean pooling.
    """

    def __init__(self, channels, reduction=4):
        super().__init__()
        mid = max(channels // reduction, 1)
        self.attn = nn.Sequential(
            nn.Conv1d(channels, mid, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid, channels, kernel_size=1, bias=False),
        )

    def forward(self, x):
        if x.dim() != 5:
            raise ValueError(f"Expected 5-D (B,C,T,H,W), got {tuple(x.shape)}")
        score = x.mean(dim=(3, 4))
        weight = self.attn(score).softmax(dim=2)
        weight = weight.unsqueeze(-1).unsqueeze(-1)
        return (x * weight).sum(dim=2)


class MAVI(nn.Module):
    def __init__(self, 
                 in_channels=1, 
                 out_channels=4,
                 bilinear=False,
                 **kwargs):
        super(MAVI, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear

        self.inc = DoubleConv3d(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1

        self.up1 = Up(512, 256 // factor, bilinear)
        self.up2 = Up(256, 128 // factor, bilinear)
        self.up3 = Up(128, 64, bilinear)
        self.outc = OutConv(64, out_channels)
        self.temporal_fuse1 = TemporalFusion(64)
        self.temporal_fuse2 = TemporalFusion(128)
        self.temporal_fuse3 = TemporalFusion(256)
        self.temporal_fuse4 = TemporalFusion(512)

    def forward(self, x):
        x_in = x[:, :, :self.out_channels, :, :]
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(self.temporal_fuse4(x4), self.temporal_fuse3(x3))
        x = self.up2(x, self.temporal_fuse2(x2))
        x = self.up3(x, self.temporal_fuse1(x1))
        logits = self.outc(x)

        logits = x_in.squeeze(1) * logits
        return torch.sum(logits, dim=1)

    def init_weights(self, pretrained=None, strict=True, **kwargs):
        if _init_weights_from_pretrained(self, pretrained, strict):
            return
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                constant_init(m.weight, 1)
                constant_init(m.bias, 0)
            if isinstance(m, nn.Conv3d):
                kaiming_init(m)
            elif isinstance(m, _BatchNorm):
                constant_init(m, 1)


class MAVI_Attention(nn.Module):
    def __init__(self,
                 in_channels=1,
                 out_channels=4,
                 bilinear=False,
                 cbam_reduction=16,
                 cbam_kernel_size=7,
                 **kwargs):
        super(MAVI_Attention, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.bilinear = bilinear

        self.inc = DoubleConv3d(in_channels, 64)
        self.down1 = Down(64, 128)
        self.down2 = Down(128, 256)
        self.down3 = Down(256, 512)
        factor = 2 if bilinear else 1

        self.up1 = Up(512, 256 // factor, bilinear)
        self.up2 = Up(256, 128 // factor, bilinear)
        self.up3 = Up(128, 64, bilinear)

        self.cbam1 = CBAM(256 // factor, reduction=cbam_reduction, spatial_kernel_size=cbam_kernel_size)
        self.cbam2 = CBAM(128 // factor, reduction=cbam_reduction, spatial_kernel_size=cbam_kernel_size)
        self.cbam3 = CBAM(64, reduction=cbam_reduction, spatial_kernel_size=cbam_kernel_size)
        self.outc = OutConv(64, out_channels)
        self.temporal_fuse1 = TemporalFusion(64)
        self.temporal_fuse2 = TemporalFusion(128)
        self.temporal_fuse3 = TemporalFusion(256)
        self.temporal_fuse4 = TemporalFusion(512)

    def forward(self, x):
        x_in = x[:, :, :self.out_channels, :, :]
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)

        x = self.up1(self.temporal_fuse4(x4), self.temporal_fuse3(x3))
        x = self.cbam1(x)
        x = self.up2(x, self.temporal_fuse2(x2))
        x = self.cbam2(x)
        x = self.up3(x, self.temporal_fuse1(x1))
        x = self.cbam3(x)
        logits = self.outc(x)

        logits = x_in.squeeze(1) * logits
        return torch.sum(logits, dim=1)

    def init_weights(self, pretrained=None, strict=True, **kwargs):
        if _init_weights_from_pretrained(self, pretrained, strict):
            return
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                constant_init(m.weight, 1)
                constant_init(m.bias, 0)
            if isinstance(m, nn.Conv3d):
                kaiming_init(m)
            elif isinstance(m, _BatchNorm):
                constant_init(m, 1)


class MAVI_Dual(nn.Module):
    def __init__(self,
                 in_channels=1,
                 out_channels=4,
                 bilinear=False,
                 spatial_channels=None,
                 cbam_reduction=16,
                 cbam_kernel_size=7,
                 **kwargs):
        super(MAVI_Dual, self).__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.spatial_channels = spatial_channels or out_channels
        self.bilinear = bilinear

        self.spatial_inc = DoubleConv2d(self.spatial_channels, 64)
        self.spatial_down1 = Down2d(64, 128)
        self.spatial_down2 = Down2d(128, 256)
        self.spatial_down3 = Down2d(256, 512)

        self.temporal_inc = DoubleConv3d(in_channels, 64)
        self.temporal_down1 = Down(64, 128)
        self.temporal_down2 = Down(128, 256)
        self.temporal_down3 = Down(256, 512)
        factor = 2 if bilinear else 1

        self.fuse1 = TSAF(64, reduction=cbam_reduction, spatial_kernel_size=cbam_kernel_size)
        self.fuse2 = TSAF(128, reduction=cbam_reduction, spatial_kernel_size=cbam_kernel_size)
        self.fuse3 = TSAF(256, reduction=cbam_reduction, spatial_kernel_size=cbam_kernel_size)
        self.fuse4 = TSAF(512, reduction=cbam_reduction, spatial_kernel_size=cbam_kernel_size)

        self.up1 = Up(512, 256 // factor, bilinear)
        self.up2 = Up(256, 128 // factor, bilinear)
        self.up3 = Up(128, 64, bilinear)
        self.outc = OutConv(64, out_channels)

    def forward(self, x):
        x_in = x[:, :, :self.out_channels, :, :]
        spatial_x = x[:, 0, :self.spatial_channels, :, :]
        temporal_x = x[:, :, self.spatial_channels:, :, :]

        spatial1 = self.spatial_inc(spatial_x)
        spatial2 = self.spatial_down1(spatial1)
        spatial3 = self.spatial_down2(spatial2)
        spatial4 = self.spatial_down3(spatial3)

        temporal1 = self.temporal_inc(temporal_x)
        temporal2 = self.temporal_down1(temporal1)
        temporal3 = self.temporal_down2(temporal2)
        temporal4 = self.temporal_down3(temporal3)

        fuse1 = self.fuse1(spatial1, temporal1.mean(dim=2))
        fuse2 = self.fuse2(spatial2, temporal2.mean(dim=2))
        fuse3 = self.fuse3(spatial3, temporal3.mean(dim=2))
        fuse4 = self.fuse4(spatial4, temporal4.mean(dim=2))

        x = self.up1(fuse4, fuse3)
        x = self.up2(x, fuse2)
        x = self.up3(x, fuse1)
        logits = self.outc(x)

        logits = x_in.squeeze(1) * logits
        return torch.sum(logits, dim=1)

    def init_weights(self, pretrained=None, strict=True, **kwargs):
        if _init_weights_from_pretrained(self, pretrained, strict):
            return
        for m in self.modules():
            if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm3d, nn.GroupNorm)):
                constant_init(m.weight, 1)
                constant_init(m.bias, 0)
            if isinstance(m, (nn.Conv2d, nn.Conv3d)):
                kaiming_init(m)
            elif isinstance(m, _BatchNorm):
                constant_init(m, 1)
