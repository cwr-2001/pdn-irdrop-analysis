# Copyright 2022 CircuitNet. All rights reserved.
"""Deployment inference runtimes (PyTorch / TorchScript / compile / FP16 / CUDA Graph)."""

from __future__ import annotations

import copy
import time
from typing import Any, Dict, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn as nn

from .common import preprocess_feature_npy, resolve_device

TensorLike = Union[np.ndarray, torch.Tensor]

_BACKENDS = (
    'pytorch',
    'torchscript',
    'compile',
    'fp16',
    'cuda_graph',
)


def enable_cuda_inference_flags() -> None:
    """Turn on cuDNN autotune for fixed-shape deploy inference."""
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True


def trace_torchscript(
        model: nn.Module,
        dummy: torch.Tensor,
        *,
        freeze: bool = True,
        optimize: bool = True) -> torch.jit.ScriptModule:
    """Trace and apply JIT inference optimizations."""
    model.eval()
    with torch.inference_mode():
        traced = torch.jit.trace(model, dummy, strict=False)
    if freeze:
        traced = torch.jit.freeze(traced)
    if optimize:
        traced = torch.jit.optimize_for_inference(traced)
    return traced


def maybe_compile(model: nn.Module, mode: str = 'reduce-overhead') -> nn.Module:
    if not hasattr(torch, 'compile'):
        raise RuntimeError('torch.compile requires PyTorch >= 2.0')
    return torch.compile(model, mode=mode)


class _CUDAGraphRunner:
    """Replay fixed-shape forwards with CUDA Graph (single static batch)."""

    def __init__(self, module: nn.Module, example: torch.Tensor):
        if example.device.type != 'cuda':
            raise ValueError('CUDA Graph requires a CUDA tensor example')
        enable_cuda_inference_flags()
        self.module = module.eval()
        self.static_input = torch.empty_like(example, dtype=example.dtype)
        self._graph = torch.cuda.CUDAGraph()
        self.static_output = None
        # Warmup alloc outside the graph.
        with torch.inference_mode():
            _ = self.module(example)
        torch.cuda.synchronize()
        with torch.inference_mode(), torch.cuda.graph(self._graph):
            self.static_output = self.module(self.static_input)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        self.static_input.copy_(x)
        self._graph.replay()
        return self.static_output


class DeployRuntime:
    """Unified deploy forward (numpy in -> numpy out)."""

    def __init__(self,
                 forward_fn,
                 device: torch.device,
                 *,
                 fp16: bool = False,
                 input_dtype: torch.dtype = torch.float32):
        self.forward_fn = forward_fn
        self.device = device
        self.fp16 = fp16 and device.type == 'cuda'
        self.input_dtype = (torch.float16 if self.fp16 else input_dtype)

    def _to_tensor(self, feature: TensorLike) -> torch.Tensor:
        if isinstance(feature, np.ndarray):
            t = torch.from_numpy(preprocess_feature_npy(feature))
        elif feature.dim() == 3:
            t = torch.from_numpy(
                preprocess_feature_npy(feature.detach().cpu().numpy()))
        else:
            t = feature
        if t.device != self.device:
            t = t.to(self.device, non_blocking=True)
        if self.fp16 and t.dtype != torch.float16:
            t = t.half()
        elif not self.fp16 and t.dtype != self.input_dtype:
            t = t.to(dtype=self.input_dtype)
        return t

    def _run_forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.fp16:
            with torch.autocast(device_type='cuda', dtype=torch.float16):
                return self.forward_fn(x)
        return self.forward_fn(x)

    @torch.inference_mode()
    def forward_tensor(self, feature: TensorLike) -> torch.Tensor:
        return self._run_forward(self._to_tensor(feature))

    def predict(self, feature: TensorLike) -> np.ndarray:
        out = self.forward_tensor(feature)
        return out.squeeze(0).detach().float().cpu().numpy()

    def benchmark(self,
                  feature: TensorLike,
                  warmup: int = 10,
                  repeats: int = 50) -> Tuple[float, np.ndarray]:
        x = self._to_tensor(feature)
        for _ in range(warmup):
            _ = self._run_forward(x)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        pred = None
        for _ in range(repeats):
            pred = self._run_forward(x)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) / repeats * 1000.0
        arr = pred.squeeze(0).detach().float().cpu().numpy()
        return ms, arr


def build_deploy_runtime(
        model: nn.Module,
        device: torch.device,
        *,
        backend: str = 'pytorch',
        compile_mode: str = 'reduce-overhead',
        example: Optional[torch.Tensor] = None,
) -> DeployRuntime:
    """Wrap ``model`` with a deploy backend."""
    backend = backend.lower()
    if backend not in _BACKENDS:
        raise ValueError(f'Unknown backend {backend!r}, choose from {_BACKENDS}')

    model = copy.deepcopy(model).eval()
    if device.type == 'cuda':
        enable_cuda_inference_flags()
    model = model.to(device)

    fp16 = backend == 'fp16'
    if fp16 and device.type == 'cuda':
        model = model.half()

    forward_fn = model
    if backend == 'compile':
        forward_fn = maybe_compile(model, mode=compile_mode)
    elif backend == 'cuda_graph':
        if example is None:
            raise ValueError('backend=cuda_graph requires ``example`` input tensor')
        if device.type != 'cuda':
            raise ValueError('backend=cuda_graph requires CUDA')
        forward_fn = _CUDAGraphRunner(model, example.to(device))

    return DeployRuntime(forward_fn, device, fp16=fp16)


def load_torchscript_runtime(
        script_path: str,
        device: Optional[torch.device] = None,
        *,
        fp16: bool = False,
) -> DeployRuntime:
    dev = device or resolve_device(False)
    module = torch.jit.load(script_path, map_location=dev)
    module.eval()
    return DeployRuntime(module, dev, fp16=fp16 and dev.type == 'cuda')


def benchmark_backends(
        runtimes: Dict[str, DeployRuntime],
        feature: TensorLike,
        *,
        warmup: int = 10,
        repeats: int = 50,
) -> Dict[str, Any]:
    """Run latency benchmark for each named runtime."""
    results = {}
    reference = None
    for name, rt in runtimes.items():
        ms, pred = rt.benchmark(feature, warmup=warmup, repeats=repeats)
        entry = {'mean_ms': ms, 'repeats': repeats, 'warmup': warmup}
        if reference is None:
            reference = pred
            entry['max_abs_diff_vs_first'] = 0.0
        else:
            entry['max_abs_diff_vs_first'] = float(
                np.max(np.abs(pred - reference)))
        results[name] = entry
    return results
