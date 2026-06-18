# Copyright 2022 CircuitNet. All rights reserved.
# Revised: fixed dim-alignment, multi-channel Sobel, weight normalisation,
#          opt.copy() in build_loss, and tightened hotspot defaults.

import functools
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F


__all__ = ['L1Loss', 'MSELoss', 'IRDropHybridLoss']


# ---------------------------------------------------------------------------
# build_loss helper
# ---------------------------------------------------------------------------

def build_loss(opt):
    """Build a loss instance from a config dict.

    A shallow copy is made so the caller's dict is never mutated.
    """
    opt = opt.copy()                        # shallow copy: do not mutate caller config
    loss_type = opt.pop('loss_type')

    _registry = {cls.__name__: cls for cls in [L1Loss, MSELoss, IRDropHybridLoss]}
    if loss_type not in _registry:
        raise KeyError(
            f"Unknown loss_type: '{loss_type}'. "
            f"Available: {list(_registry.keys())}"
        )
    loss_cls = _registry[loss_type]

    init_params = inspect.signature(loss_cls.__init__).parameters
    kwargs = {k: v for k, v in opt.items() if k in init_params}
    return loss_cls(**kwargs)


# ---------------------------------------------------------------------------
# Low-level reduction utilities
# ---------------------------------------------------------------------------

def reduce_loss(loss, reduction):
    reduction_enum = F._Reduction.get_enum(reduction)
    if reduction_enum == 0:
        return loss
    if reduction_enum == 1:
        return loss.mean()
    return loss.sum()


def mask_reduce_loss(loss, weight=None, reduction='mean', sample_wise=False):
    if weight is not None:
        assert weight.dim() == loss.dim(), (
            f"weight.dim()={weight.dim()} must equal loss.dim()={loss.dim()}"
        )
        assert weight.size(1) == 1 or weight.size(1) == loss.size(1), (
            "weight channel dim must be 1 or match loss channel dim"
        )
        loss = loss * weight

    if weight is None or reduction == 'sum':
        loss = reduce_loss(loss, reduction)
    elif reduction == 'mean':
        if weight.size(1) == 1:
            weight = weight.expand_as(loss)
        eps = 1e-12
        if sample_wise:
            spatial_dims = tuple(range(1, weight.dim()))
            weight = weight.sum(dim=spatial_dims, keepdim=True)
            loss = (loss / (weight + eps)).sum() / weight.size(0)
        else:
            loss = loss.sum() / (weight.sum() + eps)

    return loss


def masked_loss(loss_func):
    @functools.wraps(loss_func)
    def wrapper(pred, target, weight=None, reduction='mean',
                sample_wise=False, **kwargs):
        loss = loss_func(pred, target, **kwargs)
        loss = mask_reduce_loss(loss, weight, reduction, sample_wise)
        return loss
    return wrapper


@masked_loss
def l1_loss(pred, target):
    return F.l1_loss(pred, target, reduction='none')


@masked_loss
def mse_loss(pred, target):
    return F.mse_loss(pred, target, reduction='none')


# ---------------------------------------------------------------------------
# L1Loss
# ---------------------------------------------------------------------------

class L1Loss(nn.Module):
    """Weighted L1 loss.

    Args:
        loss_weight (float): Overall scalar multiplier. Default: 100.0.
        reduction (str): 'mean' | 'sum' | 'none'. Default: 'mean'.
        sample_wise (bool): Per-sample normalisation. Default: False.
    """

    def __init__(self, loss_weight=100.0, reduction='mean', sample_wise=False):
        super().__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction
        self.sample_wise = sample_wise

    def forward(self, pred, target, weight=None, **kwargs):
        return self.loss_weight * l1_loss(
            pred, target, weight,
            reduction=self.reduction,
            sample_wise=self.sample_wise,
        )


# ---------------------------------------------------------------------------
# MSELoss
# ---------------------------------------------------------------------------

class MSELoss(nn.Module):
    """Weighted MSE loss.

    Args:
        loss_weight (float): Overall scalar multiplier. Default: 100.0.
        reduction (str): 'mean' | 'sum' | 'none'. Default: 'mean'.
        sample_wise (bool): Per-sample normalisation. Default: False.
    """

    def __init__(self, loss_weight=100.0, reduction='mean', sample_wise=False):
        super().__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction
        self.sample_wise = sample_wise

    def forward(self, pred, target, weight=None, **kwargs):
        return self.loss_weight * mse_loss(
            pred, target, weight,
            reduction=self.reduction,
            sample_wise=self.sample_wise,
        )


# ---------------------------------------------------------------------------
# IRDropHybridLoss
# ---------------------------------------------------------------------------

class IRDropHybridLoss(nn.Module):
    """IR-Drop hybrid loss: weighted L1 + optional edge L1.

    Pixel-wise L1 is scaled by ``(1 + alpha * target^gamma)`` so that
    high-IR-drop (hotspot) regions contribute more to the gradient.
    An optional Sobel-edge L1 term encourages sharp boundary prediction.

    Weight normalisation keeps the effective loss magnitude stable as
    ``hotspot_alpha`` changes, preventing unintended LR sensitivity.

    Args:
        loss_weight (float): Global scalar multiplier. Default: 100.0.
        edge_weight (float): Coefficient for the edge L1 term.
            Set to 0 to disable. Default: 0.1.
        hotspot_alpha (float): Strength of hotspot up-weighting.
            Weight per pixel = ``1 + alpha * t^gamma``.
            Recommended: 3–8. Default: 5.0.
        hotspot_gamma (float): Power applied to target before weighting.
            >1 focuses more on the highest-IR pixels.
            Recommended: 1–2. Default: 2.0.
        normalize_hotspot_weight (bool): Divide the hotspot weight map by
            its mean so the overall loss scale stays constant regardless of
            ``hotspot_alpha``. Default: True.
        reduction (str): 'mean' | 'sum' | 'none'. Default: 'mean'.
        sample_wise (bool): Per-sample normalisation. Default: False.

    Example config::

        loss_cfg = dict(
            loss_type        = 'IRDropHybridLoss',
            loss_weight      = 100.0,
            edge_weight      = 0.1,
            hotspot_alpha    = 5.0,
            hotspot_gamma    = 2.0,
        )
        criterion = build_loss(loss_cfg)
    """

    def __init__(
        self,
        loss_weight=100.0,
        edge_weight=0.1,            # raised from 0.05 so edge term contributes
        hotspot_alpha=5.0,          # raised from 1.0 for stronger hotspot weighting
        hotspot_gamma=2.0,          # raised from 1.0 to focus high-drop regions
        normalize_hotspot_weight=True,   # normalize hotspot weights for stable scale
        reduction='mean',
        sample_wise=False,
    ):
        super().__init__()
        self.loss_weight = loss_weight
        self.edge_weight = float(edge_weight)
        self.hotspot_alpha = float(hotspot_alpha)
        self.hotspot_gamma = float(hotspot_gamma)
        self.normalize_hotspot_weight = normalize_hotspot_weight
        self.reduction = reduction
        self.sample_wise = sample_wise

        # Sobel kernels – registered as buffers so they move with .to(device)
        sobel_x = torch.tensor(
            [[-1.0,  0.0,  1.0],
             [-2.0,  0.0,  2.0],
             [-1.0,  0.0,  1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        sobel_y = torch.tensor(
            [[-1.0, -2.0, -1.0],
             [ 0.0,  0.0,  0.0],
             [ 1.0,  2.0,  1.0]],
            dtype=torch.float32,
        ).view(1, 1, 3, 3)
        self.register_buffer('sobel_x', sobel_x)
        self.register_buffer('sobel_y', sobel_y)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _ensure_4d(self, x):
        """Return x as (B, C, H, W), promoting (B, H, W) if needed."""
        if x.dim() == 3:
            return x.unsqueeze(1)
        if x.dim() == 4:
            return x
        raise ValueError(f"Expected 3-D or 4-D tensor, got shape {tuple(x.shape)}")

    def _align_weight(self, ref, weight):
        """Match weight rank to ref (pred / loss) for mask_reduce_loss."""
        if weight is None:
            return None
        if weight.dim() == ref.dim():
            return weight
        if weight.dim() == 4 and ref.dim() == 3:
            if weight.size(1) == 1:
                return weight.squeeze(1)
            raise ValueError(
                f"Cannot align weight {tuple(weight.shape)} to ref {tuple(ref.shape)}: "
                "channel dim > 1 requires 4-D ref"
            )
        if weight.dim() == 3 and ref.dim() == 4:
            return weight.unsqueeze(1)
        raise ValueError(
            f"Cannot align weight dim {weight.dim()} to ref dim {ref.dim()}"
        )

    def _grad_mag(self, x):
        """Sobel gradient magnitude; supports any number of channels C.

        ✅ Fix 3: process each channel independently so conv2d's
        in_channels=1 kernel is always valid, regardless of C.
        """
        x = self._ensure_4d(x).float()          # (B, C, H, W)
        B, C, H, W = x.shape
        x_flat = x.reshape(B * C, 1, H, W)      # treat every channel separately
        sobel_x = self.sobel_x.to(device=x.device, dtype=x.dtype)
        sobel_y = self.sobel_y.to(device=x.device, dtype=x.dtype)
        gx = F.conv2d(x_flat, sobel_x, padding=1)
        gy = F.conv2d(x_flat, sobel_y, padding=1)
        mag = torch.sqrt(gx * gx + gy * gy + 1e-12)
        return mag.reshape(B, C, H, W)

    def _hotspot_weight(self, pred, target, base_weight, hotspot_scale=1.0):
        """Build the per-pixel hotspot weight map.

        ✅ Fix 2: deterministic dim alignment via unsqueeze(1) rule.
        ✅ Fix 4: optional normalisation to keep loss magnitude stable.
        """
        alpha = self.hotspot_alpha * float(hotspot_scale)
        if alpha <= 0:
            return base_weight

        # Clamp target to [0, 1] (IR-Drop maps are typically normalised)
        t = target.detach().to(dtype=pred.dtype).clamp(0.0, 1.0)
        t = self._ensure_4d(t)                   # (B, 1, H, W)  or  (B,C,H,W)

        if self.hotspot_gamma != 1.0:
            t = t.pow(self.hotspot_gamma)

        hot = 1.0 + alpha * t                    # ∈ [1, 1+alpha]

        # ✅ Fix 4: normalise so mean weight ≈ 1
        if self.normalize_hotspot_weight:
            hot = hot / hot.mean().clamp(min=1e-8)

        if base_weight is not None:
            base_weight = self._align_weight(pred, base_weight)
            hot = self._align_weight(pred, hot)
            return base_weight * hot
        return self._align_weight(pred, hot)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, pred, target, weight=None, **kwargs):
        """
        Args:
            pred   (Tensor): model output,  shape (B, C, H, W) or (B, H, W).
            target (Tensor): ground truth,  same shape as pred.
            weight (Tensor | None): optional external pixel mask / weight map.
            **kwargs:
                hotspot_scale (float): runtime multiplier for hotspot_alpha.
                    Useful for curriculum schedules. Default: 1.0.
        """
        # ---------- pixel L1 with hotspot weighting ----------
        pix_weight = self._hotspot_weight(
            pred, target, weight,
            hotspot_scale=kwargs.get('hotspot_scale', 1.0),
        )
        pixel = l1_loss(
            pred, target,
            weight=pix_weight,
            reduction=self.reduction,
            sample_wise=self.sample_wise,
        )

        if self.edge_weight <= 0:
            return self.loss_weight * pixel

        # ---------- edge L1 (Sobel gradient matching) ----------
        grad_pred   = self._grad_mag(pred)
        grad_target = self._grad_mag(target.detach().float())
        edge = l1_loss(
            grad_pred, grad_target,
            weight=None,
            reduction=self.reduction,
            sample_wise=self.sample_wise,
        )

        return self.loss_weight * (pixel + self.edge_weight * edge)

    # ------------------------------------------------------------------
    # Diagnostics (call manually during training if needed)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def breakdown(self, pred, target, weight=None, **kwargs):
        """Return a dict with each loss component (detached scalars).

        Useful for TensorBoard logging::

            info = criterion.breakdown(pred, target)
            writer.add_scalars('loss', info, global_step)
        """
        pix_weight = self._hotspot_weight(
            pred, target, weight,
            hotspot_scale=kwargs.get('hotspot_scale', 1.0),
        )
        pixel = l1_loss(
            pred, target,
            weight=pix_weight,
            reduction=self.reduction,
            sample_wise=self.sample_wise,
        )

        result = {
            'pixel_l1':   (self.loss_weight * pixel).item(),
            'total':      (self.loss_weight * pixel).item(),
        }

        if self.edge_weight > 0:
            grad_pred   = self._grad_mag(pred)
            grad_target = self._grad_mag(target.detach().float())
            edge = l1_loss(
                grad_pred, grad_target,
                weight=None,
                reduction=self.reduction,
                sample_wise=self.sample_wise,
            )
            result['edge_l1'] = (self.loss_weight * self.edge_weight * edge).item()
            result['total']   += result['edge_l1']

        return result