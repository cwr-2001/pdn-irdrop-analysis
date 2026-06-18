# Copyright 2022 CircuitNet. All rights reserved.

import os
import os.path as osp

import cv2
import numpy as np

__all__ = ['save_compare_image', 'COMPARE_VMIN', 'COMPARE_VMAX', 'ERR_VMAX']


def _to_map_array(tensor):
    arr = tensor.detach().float().cpu().numpy()
    arr = np.squeeze(arr)
    if arr.ndim == 3:
        arr = arr[0]
    return arr


def _normalize_to_uint8(arr, vmin=0.0, vmax=1.0):
    """Map arr to uint8 using a fixed [vmin, vmax] range for cross-image comparison."""
    arr = np.asarray(arr, dtype=np.float32)
    if vmax <= vmin:
        return np.zeros(arr.shape, dtype=np.uint8)
    out = (arr - vmin) / (vmax - vmin)
    out = np.where(np.isfinite(out), out, 0.0)
    out = np.clip(out, 0.0, 1.0)
    return (out * 255.0).astype(np.uint8)


def _topk_mean_np(arr, frac=0.005):
    flat = np.asarray(arr, dtype=np.float64).reshape(-1)
    if flat.size == 0:
        return 0.0
    k = max(1, int(round(flat.size * frac)))
    if k >= flat.size:
        return float(flat.mean())
    return float(np.partition(flat, flat.size - k)[flat.size - k:].mean())


COMPARE_VMIN = 0.0
COMPARE_VMAX = 1.0
ERR_VMAX = 0.3

COLORBAR_HEIGHT = 18
COLORBAR_PAD_TOP = 6
COLORBAR_LABEL_PAD = 18
COLORBAR_NUM_TICKS = 5


def _make_colorbar(width, vmin, vmax, label):
    """Build a JET-coloured horizontal colorbar with numeric tick labels."""
    width = int(max(width, 32))
    ramp = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    ramp = (ramp * 255.0).astype(np.uint8)
    bar = cv2.applyColorMap(
        np.repeat(ramp, COLORBAR_HEIGHT, axis=0), cv2.COLORMAP_JET)
    canvas = cv2.copyMakeBorder(
        bar,
        COLORBAR_PAD_TOP,
        COLORBAR_LABEL_PAD + 14,
        0,
        0,
        cv2.BORDER_CONSTANT,
        value=(255, 255, 255),
    )
    cv2.rectangle(
        canvas,
        (0, COLORBAR_PAD_TOP),
        (width - 1, COLORBAR_PAD_TOP + COLORBAR_HEIGHT - 1),
        (40, 40, 40),
        1,
    )

    tick_y = COLORBAR_PAD_TOP + COLORBAR_HEIGHT + 12
    for i in range(COLORBAR_NUM_TICKS):
        t = i / max(COLORBAR_NUM_TICKS - 1, 1)
        x = int(round(t * (width - 1)))
        value = vmin + t * (vmax - vmin)
        text = '{:.2f}'.format(value)
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        tx = max(0, min(width - tw, x - tw // 2))
        cv2.putText(
            canvas, text, (tx, tick_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.line(
            canvas,
            (x, COLORBAR_PAD_TOP + COLORBAR_HEIGHT - 1),
            (x, COLORBAR_PAD_TOP + COLORBAR_HEIGHT + 2),
            (40, 40, 40),
            1,
        )

    label_y = tick_y + 16
    if label_y < canvas.shape[0] - 2:
        cv2.putText(
            canvas, label, (4, label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    return canvas


def save_compare_image(pred, target, save_path):
    """Save pred/golden/error visualization for test-time inspection.

    Uses fixed colour ranges so that absolute error is comparable across
    images, and stamps per-image MAE / RMSE / Err_m / peak values into the
    titles so the panel is self-describing for batch review.

    A JET colorbar with numeric ticks is appended below each panel so the
    pixel colours can be read quantitatively. The pred / golden bars share
    ``[COMPARE_VMIN, COMPARE_VMAX]`` (the log-normalised IR-drop label
    range); the error bar uses ``[0, ERR_VMAX]`` to match the panel clip.
    """
    pred_map = _to_map_array(pred).astype(np.float32)
    target_map = _to_map_array(target).astype(np.float32)
    err_map = np.abs(pred_map - target_map)

    mae_val = float(np.mean(err_map)) if err_map.size else 0.0
    rmse_val = float(np.sqrt(np.mean(err_map ** 2))) if err_map.size else 0.0
    pred_peak = _topk_mean_np(pred_map)
    tgt_peak = _topk_mean_np(target_map)
    if abs(tgt_peak) > 1e-12:
        err_m_val = abs(pred_peak - tgt_peak) / abs(tgt_peak) * 100.0
    else:
        err_m_val = float('nan')

    pred_img = cv2.applyColorMap(
        _normalize_to_uint8(pred_map, COMPARE_VMIN, COMPARE_VMAX), cv2.COLORMAP_JET)
    target_img = cv2.applyColorMap(
        _normalize_to_uint8(target_map, COMPARE_VMIN, COMPARE_VMAX), cv2.COLORMAP_JET)
    err_img = cv2.applyColorMap(
        _normalize_to_uint8(err_map, 0.0, ERR_VMAX), cv2.COLORMAP_JET)

    def with_title(img, lines):
        if isinstance(lines, str):
            lines = [lines]
        pad_top = 22 * len(lines) + 8
        canvas = cv2.copyMakeBorder(
            img, pad_top, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )
        for i, text in enumerate(lines):
            cv2.putText(
                canvas,
                text,
                (8, 18 + 22 * i),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 0),
                1,
                cv2.LINE_AA,
            )
        return canvas

    def with_colorbar(img, vmin, vmax, label):
        bar = _make_colorbar(img.shape[1], vmin, vmax, label)
        return cv2.vconcat([img, bar])

    err_m_text = '{:.2f}%'.format(err_m_val) if np.isfinite(err_m_val) else 'n/a'
    pred_panel = with_colorbar(
        with_title(pred_img, [
            'Prediction',
            'peak={:.3f}'.format(pred_peak),
            'range=[{:.2f},{:.2f}]'.format(COMPARE_VMIN, COMPARE_VMAX),
        ]),
        COMPARE_VMIN, COMPARE_VMAX,
        'IR-drop (log-norm)',
    )
    golden_panel = with_colorbar(
        with_title(target_img, [
            'Golden',
            'peak={:.3f}'.format(tgt_peak),
            'range=[{:.2f},{:.2f}]'.format(COMPARE_VMIN, COMPARE_VMAX),
        ]),
        COMPARE_VMIN, COMPARE_VMAX,
        'IR-drop (log-norm)',
    )
    error_panel = with_colorbar(
        with_title(err_img, [
            'Abs Error (clip {:.2f})'.format(ERR_VMAX),
            'MAE={:.4f} RMSE={:.4f}'.format(mae_val, rmse_val),
            'Err_m={}'.format(err_m_text),
        ]),
        0.0, ERR_VMAX,
        '|pred - golden|',
    )
    panel = cv2.hconcat([pred_panel, golden_panel, error_panel])
    save_dir = osp.dirname(save_path)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    cv2.imwrite(save_path, panel)
