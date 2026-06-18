# Copyright 2022 CircuitNet. All rights reserved.

import copy
import json
import os
import os.path as osp
from typing import Any, Dict, Optional

import numpy as np
import torch

# Keys consumed by ``build_model`` / MAVI_TSDE (not dataset or training).
_MODEL_KEYS = (
    'model_type',
    'in_channels',
    'out_channels',
    'spatial_channels',
    'base_channels',
    'cbam_reduction',
    'cbam_kernel_size',
    'fuse_residual_scale',
    'skip_compress_ratio',
    'output_mode',
    'pretrained',
    'test_mode',
    'strict',
)


def load_arg_dict(arg_file: str) -> Dict[str, Any]:
    with open(arg_file, 'rt') as f:
        return json.load(f)


def resolve_device(cpu: bool = False) -> torch.device:
    if cpu or not torch.cuda.is_available():
        return torch.device('cpu')
    return torch.device('cuda')


def preprocess_feature_npy(raw: np.ndarray) -> np.ndarray:
    """Match ``IRDropDataset.prepare_data`` feature layout."""
    arr = np.asarray(raw)
    if arr.ndim == 3:
        # (H, W, C) -> (1, 1, C, H, W)
        feat = arr.transpose(2, 0, 1).astype(np.float32)
        feat = np.expand_dims(feat, axis=0)
        return np.expand_dims(feat, axis=0)
    if arr.ndim == 4 and arr.shape[0] == 1:
        return arr.astype(np.float32)
    raise ValueError(
        f'Expected feature .npy with shape (H,W,C) or (1,C,H,W), got {arr.shape}')


def model_build_options(arg_dict: Dict[str, Any],
                        pretrained: Optional[str] = None) -> Dict[str, Any]:
    opt = {k: arg_dict[k] for k in _MODEL_KEYS if k in arg_dict}
    opt['test_mode'] = True
    if pretrained is not None:
        opt['pretrained'] = pretrained
    elif opt.get('pretrained'):
        opt['pretrained'] = osp.abspath(opt['pretrained'])
    return opt


def save_deploy_manifest(path: str, manifest: Dict[str, Any]) -> None:
    os.makedirs(osp.dirname(path) or '.', exist_ok=True)
    with open(path, 'wt') as f:
        json.dump(manifest, f, indent=2)
