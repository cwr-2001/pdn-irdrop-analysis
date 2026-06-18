# Copyright 2022 CircuitNet. All rights reserved.
"""Full test-set evaluation for deployed IR-drop models."""

import argparse
import copy
import json
import os
import os.path as osp
import sys
import time
from functools import partial

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

_ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from datasets.build_dataset import build_dataset
from deploy.predictor import IRDropPredictor, _TorchScriptIRDrop
from utils.metrics import build_metric, f1_confusion, f1_from_confusion, _f1_eval_kwargs


def _build_test_loader(arg_dict):
    opt = copy.deepcopy(arg_dict)
    opt['ann_file'] = opt['ann_file_test']
    opt['test_mode'] = True
    test_bs = opt.get('test_batch_size') or opt.get('batch_size', 1)
    opt['batch_size'] = int(test_bs)
    return build_dataset(opt)


@torch.inference_mode()
def _eval_pytorch_batched(predictor: IRDropPredictor, loader, arg_dict):
    metrics = {}
    for name in arg_dict['eval_metric']:
        func = build_metric(name)
        if name.upper() == 'F1':
            func = partial(func, **_f1_eval_kwargs(arg_dict))
        metrics[name] = func

    sums = {k: 0.0 for k in metrics}
    f1_totals = {'tp': 0, 'fp': 0, 'fn': 0}
    use_micro_f1 = 'F1' in metrics
    n = 0

    desc = getattr(predictor, 'backend', 'pytorch')
    for feature, label, _ in tqdm(loader, desc=f'deploy/{desc}'):
        feature = feature.to(predictor.device)
        label = label.to(predictor.device)
        pred = predictor.runtime.forward_tensor(feature)
        pred_m = pred.squeeze(1) if pred.dim() == 4 else pred

        bs = feature.size(0)
        for i in range(bs):
            t_i = label[i:i + 1]
            p_i = pred_m[i:i + 1]
            for name, fn in metrics.items():
                if name == 'F1' and use_micro_f1:
                    tp, fp, fn = f1_confusion(
                        t_i.cpu(), p_i.cpu(), **_f1_eval_kwargs(arg_dict))
                    f1_totals['tp'] += tp
                    f1_totals['fp'] += fp
                    f1_totals['fn'] += fn
                else:
                    v = fn(t_i.cpu(), p_i.cpu())
                    if v != 1:
                        sums[name] += v
            n += 1

    if use_micro_f1:
        sums['F1'] = f1_from_confusion(
            f1_totals['tp'], f1_totals['fp'], f1_totals['fn'])
    return {k: (sums[k] if k == 'F1' and use_micro_f1 else sums[k] / max(n, 1))
            for k in sums}, n


@torch.inference_mode()
def _eval_runtime_batched(runtime, loader, arg_dict, desc: str):
    metrics = {}
    for name in arg_dict['eval_metric']:
        func = build_metric(name)
        if name.upper() == 'F1':
            func = partial(func, **_f1_eval_kwargs(arg_dict))
        metrics[name] = func

    sums = {k: 0.0 for k in metrics}
    f1_totals = {'tp': 0, 'fp': 0, 'fn': 0}
    use_micro_f1 = 'F1' in metrics
    n = 0

    for feature, label, _ in tqdm(loader, desc=desc):
        label = label.to(runtime.device)
        pred_m = runtime.forward_tensor(feature).squeeze(1)

        bs = feature.size(0)
        for i in range(bs):
            t_i = label[i:i + 1]
            p_i = pred_m[i:i + 1]
            for name, fn in metrics.items():
                if name == 'F1' and use_micro_f1:
                    tp, fp, fn = f1_confusion(
                        t_i.cpu(), p_i.cpu(), **_f1_eval_kwargs(arg_dict))
                    f1_totals['tp'] += tp
                    f1_totals['fp'] += fp
                    f1_totals['fn'] += fn
                else:
                    v = fn(t_i.cpu(), p_i.cpu())
                    if v != 1:
                        sums[name] += v
            n += 1

    if use_micro_f1:
        sums['F1'] = f1_from_confusion(
            f1_totals['tp'], f1_totals['fp'], f1_totals['fn'])
    return {k: (sums[k] if k == 'F1' and use_micro_f1 else sums[k] / max(n, 1))
            for k in sums}, n


def main():
    parser = argparse.ArgumentParser(description='Deploy test-set evaluation')
    parser.add_argument('--arg_file', required=True)
    parser.add_argument('--pretrained', default=None)
    parser.add_argument('--backend', default='pytorch',
                        choices=['pytorch', 'fp16', 'compile', 'cuda_graph'],
                        help='PyTorch deploy runtime backend')
    parser.add_argument('--torchscript', default=None,
                        help='FP32 TorchScript (.torchscript.pt)')
    parser.add_argument('--torchscript_fp16', default=None,
                        help='FP16 TorchScript (.fp16.torchscript.pt); '
                        'default: sibling of --torchscript if present')
    parser.add_argument('--out_json', default=None)
    parser.add_argument('--cpu', action='store_true')
    args = parser.parse_args()

    from deploy.common import load_arg_dict
    arg_dict = load_arg_dict(args.arg_file)
    if args.pretrained:
        arg_dict['pretrained'] = args.pretrained
    if args.cpu:
        arg_dict['cpu'] = True

    loader = _build_test_loader(arg_dict)
    n_samples = len(loader.dataset)
    print(f'===> Test set: {n_samples} samples, batch_size={loader.batch_size}')

    results = {
        'n_samples': n_samples,
        'checkpoint': arg_dict.get('pretrained'),
        'backend': args.backend,
    }
    if args.backend == 'fp16' and args.cpu:
        raise ValueError('FP16 backend requires CUDA (omit --cpu)')

    t0 = time.perf_counter()
    predictor = IRDropPredictor(
        args.arg_file,
        pretrained=args.pretrained,
        cpu=args.cpu,
        backend=args.backend,
    )
    pt_metrics, n = _eval_pytorch_batched(predictor, loader, arg_dict)
    mode_key = args.backend
    results[mode_key] = pt_metrics
    results[f'{mode_key}_ms_per_sample'] = (time.perf_counter() - t0) / n * 1000

    if args.torchscript:
        ts = _TorchScriptIRDrop(args.torchscript,
                                device=str(predictor.device))
        t1 = time.perf_counter()
        ts_metrics, _ = _eval_runtime_batched(
            ts.runtime, loader, arg_dict, desc='deploy/torchscript')
        results['torchscript'] = ts_metrics
        results['torchscript_ms_per_sample'] = (time.perf_counter() - t1) / n * 1000

    if args.torchscript_fp16:
        ts_fp16_path = args.torchscript_fp16
    else:
        ts_fp16_path = None
    if ts_fp16_path:
        try:
            ts16 = _TorchScriptIRDrop(
                ts_fp16_path, device=str(predictor.device), fp16=True)
            t2 = time.perf_counter()
            ts16_metrics, _ = _eval_runtime_batched(
                ts16.runtime, loader, arg_dict, desc='deploy/torchscript_fp16')
            results['torchscript_fp16'] = ts16_metrics
            results['torchscript_fp16_ms_per_sample'] = (
                time.perf_counter() - t2) / n * 1000
        except Exception as exc:
            results['torchscript_fp16_error'] = str(exc)
            print(f'===> Skip torchscript_fp16: {exc}')

    out_path = args.out_json or osp.join(
        _ROOT, arg_dict.get('save_path', 'work_dir'), 'deploy', 'test_eval.json')
    os.makedirs(osp.dirname(out_path) or '.', exist_ok=True)
    with open(out_path, 'wt') as f:
        json.dump(results, f, indent=2)

    print('===> Deploy test results')
    metric_keys = [k for k in results
                   if isinstance(results.get(k), dict)
                   and 'NRMS' in results[k]]
    for mode in metric_keys:
        print(f'--- {mode} ---')
        for k, v in results[mode].items():
            print(f'  {k}: {v:.6f}')
        print(f'  latency: {results.get(mode + "_ms_per_sample", 0):.2f} ms/sample')
    print(f'===> Saved {out_path}')


if __name__ == '__main__':
    main()
