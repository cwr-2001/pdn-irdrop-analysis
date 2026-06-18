# Copyright 2022 CircuitNet. All rights reserved.

from functools import wraps
from inspect import getfullargspec

import os
import os.path as osp
import cv2
import numpy as np
import torch
from scipy.stats import wasserstein_distance

__all__ = ['psnr', 'ssim', 'nrms', 'nmae', 'f1', 'f1_top10', 'r2', 'pear', 'emd']


def mkdir_or_exist(dir_name, mode=0o777):
    if dir_name == '':
        return
    dir_name = osp.expanduser(dir_name)
    os.makedirs(dir_name, mode=mode, exist_ok=True)


def input_converter(apply_to=None):
    def input_converter_wrapper(old_func):
        @wraps(old_func)
        def new_func(*args, **kwargs):
            args_info = getfullargspec(old_func)
            args_to_cast = args_info.args if apply_to is None else apply_to
            new_args = []
            if args:
                arg_names = args_info.args[:len(args)]
                for i, arg_name in enumerate(arg_names):
                    if arg_name in args_to_cast:
                        new_args.append(tensor2img(args[i]))
                    else:
                        new_args.append(args[i])
            return old_func(*new_args)
        return new_func
    return input_converter_wrapper


@input_converter(apply_to=('img1', 'img2'))
def psnr(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')

    img1, img2 = img1.astype(np.float32), img2.astype(np.float32)
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    mse_value = np.mean((img1 - img2)**2)
    if mse_value == 0:
        return float('inf')
    return 20. * np.log10(255. / np.sqrt(mse_value))


def _ssim(img1, img2):
    C1 = (0.01 * 255)**2
    C2 = (0.03 * 255)**2

    img1 = img1.astype(np.float64)
    img2 = img2.astype(np.float64)
    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(img1, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(img2, -1, window)[5:-5, 5:-5]
    mu1_sq = mu1**2
    mu2_sq = mu2**2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = cv2.filter2D(img1**2, -1, window)[5:-5, 5:-5] - mu1_sq
    sigma2_sq = cv2.filter2D(img2**2, -1, window)[5:-5, 5:-5] - mu2_sq
    sigma12 = cv2.filter2D(img1 * img2, -1, window)[5:-5, 5:-5] - mu1_mu2

    ssim_map = ((2 * mu1_mu2 + C1) *
                (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) *
                                       (sigma1_sq + sigma2_sq + C2))
    return ssim_map.mean()


@input_converter(apply_to=('img1', 'img2'))
def ssim(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')
    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    ssims = []
    for i in range(img1.shape[2]):
        ssims.append(_ssim(img1[..., i], img2[..., i]))
    return np.array(ssims).mean()


@input_converter(apply_to=('ground_truth', 'prediction'))
def nrms(ground_truth, prediction, crop_border=0):
    """NRMS(x, y) = ||x - y||_2 / ((y_max - y_min) * sqrt(N)); y=ground truth, x=prediction."""
    assert ground_truth.shape == prediction.shape, (
        f'Image shapes are different: {ground_truth.shape}, {prediction.shape}.')

    if crop_border != 0:
        ground_truth = ground_truth[crop_border:-crop_border, crop_border:-crop_border, None]
        prediction = prediction[crop_border:-crop_border, crop_border:-crop_border, None]

    y = ground_truth.astype(np.float64)
    x = prediction.astype(np.float64)
    n = y.size
    l2_err = np.linalg.norm(x - y)
    y_range = y.max() - y.min()
    if y_range == 0:
        return 0.0 if l2_err == 0 else float('inf')
    return float(l2_err / (y_range * np.sqrt(n)))


def nmae(target, prediction):
    """NMAE(x, y) = ||x - y||_1 / ((y_max - y_min) * N); y=ground truth, x=prediction."""
    y = target.float().detach().cpu().squeeze().numpy().reshape(-1)
    x = prediction.float().detach().cpu().squeeze().numpy().reshape(-1)
    n = y.size
    l1_err = np.linalg.norm(x - y, ord=1)
    y_range = y.max() - y.min()
    if y_range == 0:
        return 0.0 if l1_err == 0 else float('inf')
    return float(l1_err / (y_range * n))


def f1_confusion(target, prediction, threshold=None, top_frac=None):
    """Return (tp, fp, fn) for hotspot binarization.

    Two modes (mutually exclusive):

    * **top_frac** (DATE 2025 / IRDropNet): per-image threshold = top ``top_frac``
      fraction of **ground-truth** IR-drop tiles (e.g. 0.1 → 90th percentile).
      Both GT and prediction are binarized with the same τ = quantile(y, 1−top_frac).
    * **threshold**: fixed scalar on normalized IR maps (legacy CircuitNet default).
    """
    if (threshold is None) == (top_frac is None):
        raise ValueError('Set exactly one of threshold or top_frac.')

    y = target.float().detach().cpu().squeeze().numpy().reshape(-1)
    x = prediction.float().detach().cpu().squeeze().numpy().reshape(-1)
    if top_frac is not None:
        q = 1.0 - float(top_frac)
        tau = float(np.quantile(y, q))
    else:
        tau = float(threshold)
    y_bin = y >= tau
    x_bin = x >= tau
    tp = int(np.sum(y_bin & x_bin))
    fp = int(np.sum(~y_bin & x_bin))
    fn = int(np.sum(y_bin & ~x_bin))
    return tp, fp, fn


def f1_from_confusion(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    if precision + recall == 0:
        return 0.0
    return float(2 * precision * recall / (precision + recall))


def f1(target, prediction, threshold=None, top_frac=None):
    """Per-image hotspot F1 (prefer micro F1 via f1_from_confusion in evaluate)."""
    tp, fp, fn = f1_confusion(
        target, prediction, threshold=threshold, top_frac=top_frac)
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    return f1_from_confusion(tp, fp, fn)


def f1_top10(target, prediction, top_frac=0.1):
    """Hotspot F1 with DATE-style top-10% threshold (per image, τ from GT)."""
    return f1(target, prediction, top_frac=top_frac)


def r2(target, prediction):
    """R^2 = 1 - sum((y_i - x_i)^2) / sum((y_i - y_bar)^2); y=ground truth, x=prediction."""
    y = target.float().detach().cpu().squeeze().numpy().reshape(-1)
    x = prediction.float().detach().cpu().squeeze().numpy().reshape(-1)
    ss_res = np.sum((y - x) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0
    return float(1.0 - ss_res / ss_tot)


def pear(target, prediction):
    """Pearson correlation (Pear), per sample over all tiles.

    Pear = sum_i (v_i - v_bar)(p_i - p_bar)
           / (sqrt(sum_i (v_i - v_bar)^2) * sqrt(sum_i (p_i - p_bar)^2))

    v_i: ground-truth IR-drop, p_i: prediction, n = number of tiles.
    Higher is better (1 = perfect linear correlation).
    """
    y = target.float().detach().cpu().squeeze().numpy().reshape(-1)
    x = prediction.float().detach().cpu().squeeze().numpy().reshape(-1)
    y_c = y - y.mean()
    x_c = x - x.mean()
    denom = np.sqrt(np.sum(y_c ** 2) * np.sum(x_c ** 2))
    if denom == 0:
        return 1.0 if np.allclose(y, x) else 0.0
    return float(np.sum(y_c * x_c) / denom)


def _get_histogram(img):
    h, w = img.shape
    hist = [0.0] * 256
    for i in range(h):
        for j in range(w):
            hist[img[i, j]] += 1
    return np.array(hist) / float(h * w)


def _normalize_exposure(img):
    img = img.astype(int)
    hist = _get_histogram(img)
    cdf = np.array([sum(hist[:i + 1]) for i in range(len(hist))])
    sk = np.uint8(255 * cdf)
    height, width = img.shape
    normalized = np.zeros_like(img)
    for i in range(height):
        for j in range(width):
            normalized[i, j] = sk[img[i, j]]
    return normalized.astype(int)


@input_converter(apply_to=('img1', 'img2'))
def emd(img1, img2, crop_border=0):
    assert img1.shape == img2.shape, (
        f'Image shapes are different: {img1.shape}, {img2.shape}.')

    if crop_border != 0:
        img1 = img1[crop_border:-crop_border, crop_border:-crop_border, None]
        img2 = img2[crop_border:-crop_border, crop_border:-crop_border, None]

    img1 = _normalize_exposure(np.squeeze(img1, axis=2))
    img2 = _normalize_exposure(np.squeeze(img2, axis=2))
    return wasserstein_distance(_get_histogram(img1), _get_histogram(img2))


def tensor2img(tensor, out_type=np.uint8, min_max=(0, 1)):
    if not (torch.is_tensor(tensor) or
            (isinstance(tensor, list)
             and all(torch.is_tensor(t) for t in tensor))):
        raise TypeError(
            f'tensor or list of tensors expected, got {type(tensor)}')

    if torch.is_tensor(tensor):
        tensor = [tensor]
    result = []
    for _tensor in tensor:
        _tensor = _tensor.squeeze(0).squeeze(0)
        _tensor = _tensor.float().detach().cpu().clamp_(*min_max)
        _tensor = (_tensor - min_max[0]) / (min_max[1] - min_max[0])
        n_dim = _tensor.dim()

        if n_dim == 3:
            img_np = _tensor.numpy()
            img_np = np.transpose(img_np[:, :, :], (2, 0, 1))
        elif n_dim == 2:
            img_np = _tensor.numpy()[..., None]
        else:
            raise ValueError('Only support 4D, 3D or 2D tensor. '
                             f'But received with dimension: {n_dim}')
        if out_type == np.uint8:
            img_np = (img_np * 255.0).round()
        img_np = img_np.astype(out_type)
        result.append(img_np)
    result = result[0] if len(result) == 1 else result
    return result


def _f1_eval_kwargs(arg_dict):
    """Kwargs for hotspot F1 (DATE top-10% or legacy fixed threshold)."""
    if arg_dict.get('f1_mode', 'top10') == 'top10':
        return {'top_frac': float(arg_dict.get('f1_top_frac', 0.1))}
    return {'threshold': arg_dict['threshold']}


def build_metric(metric_name):
    fn = globals().get(metric_name.lower())
    if fn is None:
        raise KeyError(f'Unknown metric: {metric_name!r}. Available: {__all__}')
    return fn
