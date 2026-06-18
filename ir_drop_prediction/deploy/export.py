# Copyright 2022 CircuitNet. All rights reserved.

import argparse
import copy
import json
import os
import os.path as osp
import sys

import torch

# Project root on path when invoked as ``python -m deploy.export``.
_ROOT = osp.abspath(osp.join(osp.dirname(__file__), '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from models.build_model import build_model

from .common import load_arg_dict, model_build_options, save_deploy_manifest
from .runtime import enable_cuda_inference_flags, trace_torchscript


def _dummy_input(device: torch.device) -> torch.Tensor:
    # Zeros match typical normalized feature range better than randn for trace check.
    return torch.zeros(1, 1, 25, 256, 256, device=device)


def export_artifacts(arg_file: str,
                     out_dir: str,
                     pretrained: str = None,
                     cpu: bool = False,
                     export_onnx: bool = True,
                     export_torchscript: bool = True,
                     export_torchscript_fp16: bool = True,
                     opset: int = 17) -> dict:
    """Export deployable bundles next to the training checkpoint."""
    arg_dict = load_arg_dict(arg_file)
    if pretrained:
        arg_dict['pretrained'] = pretrained

    device = torch.device('cpu' if cpu else (
        'cuda' if torch.cuda.is_available() else 'cpu'))
    opt = model_build_options(arg_dict, pretrained=arg_dict.get('pretrained'))
    ckpt = opt.get('pretrained')
    if ckpt and not osp.isabs(ckpt):
        ckpt = osp.join(_ROOT, ckpt)
        opt['pretrained'] = ckpt

    if device.type == 'cuda':
        enable_cuda_inference_flags()
    model = build_model(copy.deepcopy(opt)).to(device).eval()
    dummy = _dummy_input(device)

    os.makedirs(out_dir, exist_ok=True)
    manifest = {
        'task': arg_dict.get('task'),
        'model_type': arg_dict.get('model_type'),
        'checkpoint': ckpt,
        'input_shape': [1, 1, 25, 256, 256],
        'output_shape': [1, 256, 256],
        'spatial_channels': arg_dict.get('spatial_channels'),
        'out_channels': arg_dict.get('out_channels'),
        'feature_channels': 25,
        'device_used_for_export': str(device),
    }

    if export_torchscript:
        ts_path = osp.join(out_dir, 'mavi_tsde.torchscript.pt')
        traced = trace_torchscript(model, dummy)
        traced.save(ts_path)
        with torch.inference_mode():
            ref = model(dummy)
            chk = traced(dummy)
        manifest['torchscript'] = ts_path
        manifest['torchscript_max_abs_diff'] = float((ref - chk).abs().max().cpu())
        manifest['torchscript_optimized'] = True

        # FP16 TorchScript may fail on some cuDNN stacks (fused conv engines).
        if export_torchscript_fp16 and device.type == 'cuda':
            ts_fp16_path = osp.join(out_dir, 'mavi_tsde.fp16.torchscript.pt')
            model_fp16 = copy.deepcopy(model).half()
            dummy_fp16 = dummy.half()
            traced_fp16 = trace_torchscript(model_fp16, dummy_fp16)
            traced_fp16.save(ts_fp16_path)
            with torch.inference_mode():
                ref_fp16 = model_fp16(dummy_fp16)
                chk_fp16 = traced_fp16(dummy_fp16)
            manifest['torchscript_fp16'] = ts_fp16_path
            manifest['torchscript_fp16_max_abs_diff'] = float(
                (ref_fp16 - chk_fp16).abs().max().cpu())

    if export_onnx:
        try:
            onnx_path = osp.join(out_dir, 'mavi_tsde.onnx')
            torch.onnx.export(
                model,
                dummy,
                onnx_path,
                input_names=['feature'],
                output_names=['irdrop'],
                opset_version=opset,
                dynamic_axes={'feature': {0: 'batch'}, 'irdrop': {0: 'batch'}},
                do_constant_folding=True,
            )
            manifest['onnx'] = onnx_path
            manifest['onnx_bytes'] = osp.getsize(onnx_path)
        except Exception as exc:
            manifest['onnx_error'] = str(exc)

    manifest_path = osp.join(out_dir, 'deploy_manifest.json')
    save_deploy_manifest(manifest_path, manifest)

    # Copy arg snapshot for reproducibility
    with open(osp.join(out_dir, 'deploy_arg.json'), 'wt') as f:
        json.dump(arg_dict, f, indent=2)

    return manifest


def main():
    parser = argparse.ArgumentParser(
        description='Export MAVI_TSDE for deployment (TorchScript + ONNX).')
    parser.add_argument('--arg_file', required=True,
                        help='Training arg.json (e.g. work_dir/irdrop_m1_followpin/arg.json)')
    parser.add_argument('--pretrained', default=None,
                        help='Override checkpoint path')
    parser.add_argument('--out_dir', default=None,
                        help='Output directory (default: <save_path>/deploy)')
    parser.add_argument('--cpu', action='store_true',
                        help='Export on CPU')
    parser.add_argument('--no_onnx', action='store_true')
    parser.add_argument('--no_torchscript', action='store_true')
    parser.add_argument('--no_torchscript_fp16', action='store_true')
    parser.add_argument('--opset', type=int, default=17)
    args = parser.parse_args()

    arg_dict = load_arg_dict(args.arg_file)
    out_dir = args.out_dir or osp.join(
        _ROOT, arg_dict.get('save_path', 'work_dir/deploy'), 'deploy')

    manifest = export_artifacts(
        args.arg_file,
        out_dir,
        pretrained=args.pretrained,
        cpu=args.cpu,
        export_onnx=not args.no_onnx,
        export_torchscript=not args.no_torchscript,
        export_torchscript_fp16=not args.no_torchscript_fp16,
        opset=args.opset,
    )
    print('===> Deployment artifacts written to:', out_dir)
    print(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
