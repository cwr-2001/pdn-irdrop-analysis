# Copyright 2022 CircuitNet. All rights reserved.
"""Compare deploy backends on a single feature .npy (latency + numeric drift)."""

import argparse
import copy
import json
import os
import os.path as osp
import sys

import numpy as np
import torch

_ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from deploy.common import load_arg_dict, model_build_options, resolve_device
from deploy.predictor import IRDropPredictor, _TorchScriptIRDrop
from deploy.runtime import benchmark_backends, build_deploy_runtime
from models.build_model import build_model


def _parse_args():
    p = argparse.ArgumentParser(
        description='Benchmark MAVI_TSDE deploy backends on one sample.')
    p.add_argument('--arg_file', required=True)
    p.add_argument('--pretrained', default=None)
    p.add_argument('--feature', required=True,
                   help='Feature .npy (H,W,25)')
    p.add_argument('--torchscript', default=None,
                   help='Optimized TorchScript path (optional)')
    p.add_argument('--out_json', default=None)
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--warmup', type=int, default=20)
    p.add_argument('--repeats', type=int, default=100)
    p.add_argument('--skip_compile', action='store_true',
                   help='Skip torch.compile (slow first run)')
    p.add_argument('--skip_cuda_graph', action='store_true',
                   help='Skip CUDA Graph capture')
    return p.parse_args()


def main():
    args = _parse_args()
    raw = np.load(args.feature)
    device = resolve_device(args.cpu)

    arg_dict = load_arg_dict(args.arg_file)
    opt = model_build_options(arg_dict, pretrained=args.pretrained)
    if opt.get('pretrained') and not osp.isabs(opt['pretrained']):
        opt['pretrained'] = osp.join(_ROOT, opt['pretrained'])

    example = torch.zeros(1, 1, 25, 256, 256, device=device)

    def _fresh_model():
        return build_model(copy.deepcopy(opt)).to(device).eval()

    runtimes = {
        'pytorch': build_deploy_runtime(_fresh_model(), device, backend='pytorch'),
        'fp16': build_deploy_runtime(_fresh_model(), device, backend='fp16'),
    }
    if not args.skip_compile:
        try:
            runtimes['compile'] = build_deploy_runtime(
                _fresh_model(), device, backend='compile')
        except Exception as exc:
            print(f'===> Skip compile: {exc}')
    if device.type == 'cuda' and not args.skip_cuda_graph:
        try:
            runtimes['cuda_graph'] = build_deploy_runtime(
                _fresh_model(), device, backend='cuda_graph', example=example)
        except Exception as exc:
            print(f'===> Skip cuda_graph: {exc}')

    if args.torchscript:
        runtimes['torchscript'] = _TorchScriptIRDrop(
            args.torchscript, device=str(device)).runtime
        ts_fp16 = args.torchscript.replace(
            '.torchscript.pt', '.fp16.torchscript.pt')
        if osp.isfile(ts_fp16):
            try:
                runtimes['torchscript_fp16'] = _TorchScriptIRDrop(
                    ts_fp16, device=str(device), fp16=True).runtime
                # Sanity check (some cuDNN builds reject fused fp16 conv).
                _ = runtimes['torchscript_fp16'].predict(raw)
            except Exception as exc:
                print(f'===> Skip torchscript_fp16: {exc}')
                runtimes.pop('torchscript_fp16', None)

    results = benchmark_backends(
        runtimes, raw, warmup=args.warmup, repeats=args.repeats)

    report = {
        'feature': args.feature,
        'device': str(device),
        'warmup': args.warmup,
        'repeats': args.repeats,
        'results': results,
    }
    out = args.out_json or osp.join(
        osp.dirname(args.arg_file), 'deploy', 'benchmark_backends.json')
    os.makedirs(osp.dirname(out) or '.', exist_ok=True)
    with open(out, 'wt') as f:
        json.dump(report, f, indent=2)

    print('===> Deploy backend benchmark')
    base_ms = results.get('pytorch', {}).get('mean_ms')
    for name, row in results.items():
        ms = row['mean_ms']
        speedup = (base_ms / ms) if base_ms and name != 'pytorch' else 1.0
        diff = row.get('max_abs_diff_vs_first', 0.0)
        extra = f'  speedup={speedup:.2f}x' if name != 'pytorch' else ''
        print(f'  {name:16s}  {ms:7.2f} ms  max|diff|={diff:.4e}{extra}')
    print(f'===> Saved {out}')


if __name__ == '__main__':
    main()
