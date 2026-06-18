#!/usr/bin/env python3
"""Visualize macro_region / cell_density / IR_drop with macro areas shown as black."""

import argparse
import os
import shutil
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from utils.visualization import (  # noqa: E402
    COMPARE_VMIN,
    _make_colorbar,
    _normalize_to_uint8,
    _topk_mean_np,
)

MACRO_DIR = os.environ.get('CIRCUITNET_MACRO_DIR', './data/macro_region')
CELL_DIR = os.environ.get('CIRCUITNET_CELL_DIR', './data/cell_density')
IR_DIR = os.environ.get('CIRCUITNET_IR_DIR', './data/IR_drop')

MACRO_VMAX = 1.0
CELL_VMAX = 16.0
IR_VMAX = 17.0


def _macro_mask(macro_arr):
    return np.asarray(macro_arr, dtype=np.float32) > 0.5


def _apply_macro_black(gray, macro_arr):
    """Force macro-region pixels to black (matches macro_region white -> black)."""
    mask = _macro_mask(macro_arr)
    out = gray.copy()
    out[mask] = 0
    return out


def _to_gray_jpg(arr, path, macro_arr=None):
    rot = np.rot90(np.asarray(arr, dtype=np.float64), 1)
    if rot.max() == 0:
        gray = np.zeros(rot.shape, dtype=np.uint8)
    else:
        norm = (rot - rot.min()) / (rot.max() - rot.min())
        gray = (255 * norm).astype(np.uint8)
    if macro_arr is not None:
        mask_rot = np.rot90(_macro_mask(macro_arr), 1)
        gray[mask_rot] = 0
    cv2.imwrite(path, gray)


def _with_title(img, lines):
    if isinstance(lines, str):
        lines = [lines]
    pad_top = 22 * len(lines) + 8
    canvas = cv2.copyMakeBorder(
        img, pad_top, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    for i, text in enumerate(lines):
        cv2.putText(
            canvas, text, (8, 18 + 22 * i),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def _with_colorbar(img, vmin, vmax, label):
    bar = _make_colorbar(img.shape[1], vmin, vmax, label)
    return cv2.vconcat([img, bar])


def _jet_panel(arr, vmin, vmax, title_lines, colorbar_label, macro_arr=None):
    data = np.asarray(arr, dtype=np.float32)
    jet = cv2.applyColorMap(_normalize_to_uint8(data, vmin, vmax), cv2.COLORMAP_JET)
    if macro_arr is not None:
        mask = _macro_mask(macro_arr)
        jet[mask] = 0
    peak = _topk_mean_np(data)
    lines = list(title_lines) + [
        'peak={:.3f}'.format(peak),
        'range=[{:.2f},{:.2f}]'.format(vmin, vmax),
    ]
    return _with_colorbar(_with_title(jet, lines), vmin, vmax, colorbar_label)


def save_sample(name, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    macro = np.load(os.path.join(MACRO_DIR, name))
    cell = np.load(os.path.join(CELL_DIR, name))
    ir = np.load(os.path.join(IR_DIR, name))

    # macro_region: white (macro) -> black; routable area stays black in gray
    _to_gray_jpg(macro, os.path.join(out_dir, 'macro_region_gray.jpg'), macro_arr=macro)

    # cell_density: macro-masked regions forced to black
    _to_gray_jpg(cell, os.path.join(out_dir, 'cell_density_gray.jpg'), macro_arr=macro)

    _to_gray_jpg(ir, os.path.join(out_dir, 'IR_drop_gray.jpg'))

    macro_panel = _jet_panel(
        macro, COMPARE_VMIN, MACRO_VMAX,
        ['macro_region'], 'macro_region (0/1)', macro_arr=macro)
    cell_panel = _jet_panel(
        cell, COMPARE_VMIN, CELL_VMAX,
        ['cell_density'], 'cell density', macro_arr=macro)
    ir_panel = _jet_panel(
        ir, COMPARE_VMIN, IR_VMAX,
        ['IR_drop'], 'IR drop (decompressed)')

    cv2.imwrite(os.path.join(out_dir, 'macro_region_jet.png'), macro_panel)
    cv2.imwrite(os.path.join(out_dir, 'cell_density_jet.png'), cell_panel)
    cv2.imwrite(os.path.join(out_dir, 'IR_drop_jet.png'), ir_panel)

    combo = cv2.hconcat([macro_panel, cell_panel, ir_panel])
    cv2.imwrite(os.path.join(out_dir, 'macro_cell_irdrop_compare.png'), combo)
    return combo.shape


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-root', default='./output/visualizations_batch')
    parser.add_argument('--single-vis',
                        default='./output/visualizations')
    parser.add_argument('-n', '--num', type=int, default=10)
    parser.add_argument(
        '--name', type=str, default=None,
        help='single sample basename (no .npy), e.g. 8861-zero-riscy-a-3-c5-u0.75-m2-p7-f1')
    parser.add_argument('--clean', action='store_true', help='remove out-root before writing')
    args = parser.parse_args()

    if args.name:
        name = args.name
        for d in (MACRO_DIR, CELL_DIR, IR_DIR):
            path = os.path.join(d, name)
            if not os.path.isfile(path):
                raise FileNotFoundError('missing: {}'.format(path))
        out_dir = os.path.join(args.out_root, name)
        if args.clean and os.path.isdir(out_dir):
            shutil.rmtree(out_dir)
        os.makedirs(args.out_root, exist_ok=True)
        shape = save_sample(name, out_dir)
        print('{} -> {} shape={}'.format(name, out_dir, shape))
        return

    names = sorted(os.listdir(MACRO_DIR))[:args.num]

    if args.clean and os.path.isdir(args.out_root):
        shutil.rmtree(args.out_root)
    os.makedirs(args.out_root, exist_ok=True)

    for i, name in enumerate(names, 1):
        out_dir = os.path.join(args.out_root, name)
        shape = save_sample(name, out_dir)
        print('[{}/{}] {} -> {} shape={}'.format(i, len(names), name, out_dir, shape))

    sample = '1-RISCY-a-1-c2-u0.7-m1-p1-f0'
    if sample in names or os.path.isfile(os.path.join(MACRO_DIR, sample)):
        single_dir = os.path.join(args.single_vis, sample)
        if os.path.isdir(single_dir):
            shutil.rmtree(single_dir)
        save_sample(sample, single_dir)
        print('single sample ->', single_dir)


if __name__ == '__main__':
    main()
