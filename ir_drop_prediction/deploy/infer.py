# Copyright 2022 CircuitNet. All rights reserved.

import argparse
import os
import os.path as osp
import sys

import numpy as np

_ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from deploy.predictor import IRDropPredictor, _TorchScriptIRDrop
from utils.visualization import save_compare_image


def _parse_args():
    p = argparse.ArgumentParser(
        description='Deploy-time IR-drop inference (single .npy or ann CSV list).')
    p.add_argument('--arg_file', default=None,
                   help='Required for PyTorch checkpoint mode; optional with --torchscript')
    p.add_argument('--pretrained', default=None,
                   help='PyTorch checkpoint (default: from arg.json)')
    p.add_argument('--torchscript', default=None,
                   help='Use exported .torchscript.pt instead of PyTorch checkpoint')
    p.add_argument('--backend', default='pytorch',
                   choices=['pytorch', 'compile', 'fp16', 'cuda_graph'],
                   help='Inference backend when loading PyTorch checkpoint')
    p.add_argument('--compile_mode', default='reduce-overhead',
                   help='torch.compile mode (backend=compile)')
    p.add_argument('--feature', default=None,
                   help='Single feature .npy path (H,W,25)')
    p.add_argument('--ann_file', default=None,
                   help='CSV with feature,label paths (label optional for infer)')
    p.add_argument('--dataroot', default=None,
                   help='Prefix for paths in ann_file')
    p.add_argument('--out_dir', default='deploy_outputs',
                   help='Directory for prediction .npy / PNG')
    p.add_argument('--limit', type=int, default=0,
                   help='Max samples from ann_file (0 = all)')
    p.add_argument('--cpu', action='store_true')
    p.add_argument('--benchmark', action='store_true',
                   help='Print ms/sample on first sample')
    p.add_argument('--save_png', action='store_true',
                   help='Save heatmap PNG (needs label for compare or pred-only)')
    return p.parse_args()


def _iter_feature_paths(args):
    if args.feature:
        yield args.feature, None
        return
    if not args.ann_file:
        raise ValueError('Provide --feature or --ann_file')

    dataroot = args.dataroot
    count = 0
    with open(args.ann_file, 'rt') as fin:
        for line in fin:
            parts = line.strip().split(',')
            if not parts or not parts[0]:
                continue
            feat = parts[0]
            label = parts[1] if len(parts) > 1 else None
            if dataroot:
                feat = osp.join(dataroot, feat)
                if label:
                    label = osp.join(dataroot, label)
            yield feat, label
            count += 1
            if args.limit and count >= args.limit:
                break


def main():
    args = _parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    if args.torchscript:
        predictor = _TorchScriptIRDrop(
            args.torchscript,
            device='cpu' if args.cpu else None,
            fp16=(args.backend == 'fp16'),
        )
    else:
        if not args.arg_file:
            raise ValueError('--arg_file is required without --torchscript')
        predictor = IRDropPredictor(
            args.arg_file,
            pretrained=args.pretrained,
            cpu=args.cpu,
            backend=args.backend,
            compile_mode=args.compile_mode,
        )

    first = True
    for feat_path, label_path in _iter_feature_paths(args):
        raw = np.load(feat_path)
        if first and args.benchmark:
            ms, pred = predictor.benchmark(raw)
            print(f'===> Benchmark: {ms:.2f} ms/sample ({feat_path})')
            first = False
        else:
            pred = predictor.predict(raw)

        stem = osp.splitext(osp.basename(feat_path))[0]
        out_npy = osp.join(args.out_dir, f'{stem}_irdrop_pred.npy')
        np.save(out_npy, pred)
        print(f'===> Saved {out_npy}  shape={pred.shape}  '
              f'min={pred.min():.4f} max={pred.max():.4f}')

        if args.save_png:
            if label_path and osp.isfile(label_path):
                label = np.load(label_path)
                if label.ndim == 3:
                    label = label.transpose(2, 0, 1).squeeze()
                t = __import__('torch').from_numpy(
                    label.astype('float32')).unsqueeze(0).unsqueeze(0)
                p = __import__('torch').from_numpy(
                    pred.astype('float32')).unsqueeze(0)
            else:
                t = __import__('torch').zeros(1, 1, pred.shape[0], pred.shape[1])
                p = __import__('torch').from_numpy(
                    pred.astype('float32')).unsqueeze(0)
            png_path = osp.join(args.out_dir, f'{stem}_irdrop.png')
            save_compare_image(p, t, png_path)
            print(f'===> Saved {png_path}')


if __name__ == '__main__':
    main()
