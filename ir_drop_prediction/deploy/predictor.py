# Copyright 2022 CircuitNet. All rights reserved.

import copy
import os.path as osp
from typing import Optional, Tuple, Union

import numpy as np
import torch

from models.build_model import build_model

from .common import (
    load_arg_dict,
    model_build_options,
    resolve_device,
)
from .runtime import (
    DeployRuntime,
    build_deploy_runtime,
    load_torchscript_runtime,
)

TensorLike = Union[np.ndarray, torch.Tensor]


class IRDropPredictor:
    """Production inference wrapper for MAVI-family IR-Drop models.

    Args:
        backend: ``pytorch`` | ``compile`` | ``fp16`` | ``cuda_graph``
        torchscript: if set, load optimized TorchScript instead of checkpoint

    Example:
        predictor = IRDropPredictor('configs/mavi_tsde_m1_m8_n28.json',
                                    pretrained='../checkpoints/....pth')
        heatmap = predictor.predict(feature_npy)  # (256, 256) float32
    """

    def __init__(self,
                 arg_file: str,
                 pretrained: Optional[str] = None,
                 cpu: bool = False,
                 backend: str = 'pytorch',
                 compile_mode: str = 'reduce-overhead',
                 torchscript: Optional[str] = None):
        self.arg_dict = load_arg_dict(arg_file)
        if cpu:
            self.arg_dict['cpu'] = True
        self.device = resolve_device(cpu or self.arg_dict.get('cpu', False))
        self.backend = backend

        if torchscript:
            self.runtime = load_torchscript_runtime(
                torchscript, self.device, fp16=(backend == 'fp16'))
            self.model = self.runtime.forward_fn
            self.checkpoint_path = torchscript
        else:
            opt = model_build_options(self.arg_dict, pretrained=pretrained)
            ckpt = opt.get('pretrained')
            if ckpt and not osp.isabs(ckpt):
                project_root = osp.abspath(
                    osp.join(osp.dirname(__file__), '..'))
                ckpt = osp.join(project_root, ckpt)
                opt['pretrained'] = ckpt
            self.checkpoint_path = ckpt

            model = build_model(copy.deepcopy(opt)).to(self.device)
            example = torch.zeros(
                1, 1, 25, 256, 256, device=self.device)
            self.runtime = build_deploy_runtime(
                model,
                self.device,
                backend=backend,
                compile_mode=compile_mode,
                example=example,
            )
            self.model = model

    @torch.inference_mode()
    def predict(self, feature: TensorLike) -> np.ndarray:
        """Run forward pass; returns (256, 256) float32 IR-drop map."""
        pred = self.runtime.forward_tensor(feature)
        return pred.squeeze(0).detach().float().cpu().numpy()

    def benchmark(self,
                  feature: TensorLike,
                  warmup: int = 10,
                  repeats: int = 50) -> Tuple[float, np.ndarray]:
        """Return (milliseconds_per_sample, prediction)."""
        return self.runtime.benchmark(
            feature, warmup=warmup, repeats=repeats)

    @classmethod
    def from_torchscript(cls,
                         script_path: str,
                         device: Optional[str] = None,
                         *,
                         fp16: bool = False) -> '_TorchScriptIRDrop':
        return _TorchScriptIRDrop(script_path, device=device, fp16=fp16)


class _TorchScriptIRDrop:
    """Lightweight runtime that only needs exported ``.torchscript.pt``."""

    def __init__(self,
                 script_path: str,
                 device: Optional[str] = None,
                 *,
                 fp16: bool = False):
        if device is not None:
            dev = torch.device(device)
        else:
            dev = resolve_device(False)
        self.device = dev
        self.runtime = load_torchscript_runtime(
            script_path, dev, fp16=fp16)

    @torch.inference_mode()
    def predict(self, feature: TensorLike) -> np.ndarray:
        return self.runtime.predict(feature)

    def benchmark(self,
                  feature: TensorLike,
                  warmup: int = 10,
                  repeats: int = 50) -> Tuple[float, np.ndarray]:
        return self.runtime.benchmark(
            feature, warmup=warmup, repeats=repeats)

    @property
    def module(self):
        return self.runtime.forward_fn
