"""E006 experimental role-aware ink segmenter (small U-Net, trained from scratch). RESEARCH ONLY.

Requires PyTorch (optional dependency). The classical product never imports this module.
Outputs four independent sigmoid maps (multilabel): ``pen``, ``stamp``, ``print`` latent
presence and ``hidden`` (ink present but hidden under an opaque layer). The estimator turns
them into a :class:`StampEstimate`; deletion is only ever applied through the evaluation-only
path (:mod:`osv.evaluation.proposal_controls`). Product remover R-M1c applies nothing.

The estimator receives the image only: no reference signature, filename or ground truth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np
import torch
from torch import nn

from osv.segmentation.stamp_estimate import EstimatorParams, StampEstimate, _dilate, _luma, _paper_estimate

ESTIMATOR_NAME = "role_aware_unet_e006"
ESTIMATOR_VERSION = "0.1.0"
CHANNELS = (16, 32, 64, 128, 192)


def _block(cin: int, cout: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                         nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class UNet(nn.Module):
    def __init__(self, channels=CHANNELS, n_out: int = 4):
        super().__init__()
        self.downs = nn.ModuleList()
        cin = 3
        for c in channels:
            self.downs.append(_block(cin, c))
            cin = c
        self.ups = nn.ModuleList()
        self.decs = nn.ModuleList()
        for c in reversed(channels[:-1]):
            self.ups.append(nn.ConvTranspose2d(cin, c, 2, stride=2))
            self.decs.append(_block(2 * c, c))
            cin = c
        self.head = nn.Conv2d(cin, n_out, 1)
        self.pool = nn.MaxPool2d(2)

    @property
    def stride(self) -> int:
        return 2 ** (len(self.downs) - 1)

    def forward(self, x):
        skips = []
        for i, d in enumerate(self.downs):
            x = d(x)
            if i < len(self.downs) - 1:
                skips.append(x)
                x = self.pool(x)
        for up, dec, s in zip(self.ups, self.decs, reversed(skips)):
            x = dec(torch.cat([up(x), s], 1))
        return self.head(x)


def n_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def to_input(images: np.ndarray) -> torch.Tensor:
    """uint8 (N, H, W, 3) or (H, W, 3) -> float tensor (N, 3, H, W) in [-0.5, 0.5]."""
    if images.ndim == 3:
        images = images[None]
    return torch.from_numpy(np.ascontiguousarray(images.transpose(0, 3, 1, 2))).float() / 255.0 - 0.5


@torch.no_grad()
def predict(model: nn.Module, image_rgb: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Sigmoid maps (4, H, W) float32 for an image of any size (reflect-padded to the stride)."""
    model.eval()
    h, w = image_rgb.shape[:2]
    s = model.stride
    ph, pw = (-h) % s, (-w) % s
    img = cv2.copyMakeBorder(image_rgb, 0, ph, 0, pw, cv2.BORDER_REFLECT) if (ph or pw) else image_rgb
    out = torch.sigmoid(model(to_input(img).to(device))).float().cpu().numpy()[0]
    return out[:, :h, :w]


@dataclass(frozen=True)
class LearnedParams:
    """Decision thresholds; chosen on the E006 selection subset only, then frozen."""
    t_stamp: float = 0.8  # p_stamp at or above: confident stamp
    t_pen: float = 0.2  # p_pen at or above (dilated by guard_radius): handwriting may be here
    guard_radius: int = 1
    t_hidden: float = 0.3  # p_hidden at or above: hidden ink, never deletable
    t_any: float = 0.5  # any channel at or above: ink
    max_uncertain_share: float = 0.5  # stamp-like pixels that are uncertain/guarded above this -> review
    min_stamp_pixels: int = 150


def estimate_from_probs(image_rgb: np.ndarray, probs: np.ndarray, params: LearnedParams = LearnedParams(),
                        paper_rgb: np.ndarray | None = None) -> StampEstimate:
    p_pen, p_stamp, p_print, p_hidden = probs
    img = image_rgb.astype(np.float32)
    cp = EstimatorParams()
    paper = _paper_estimate(img, cp) if paper_rgb is None else paper_rgb
    darkness = np.clip(1.0 - _luma(img) / np.maximum(_luma(paper), 1.0), 0.0, 1.0)
    ink = (darkness >= cp.ink_darkness) | (probs[:3].max(0) >= params.t_any)
    stamp_like = (p_stamp >= 0.5) & ink
    confident = (p_stamp >= params.t_stamp) & ink
    guard = _dilate(p_pen >= params.t_pen, params.guard_radius) | (p_hidden >= params.t_hidden) | (p_print >= 0.5)
    ambiguous = stamp_like & (guard | ~confident)
    deletable = confident & ~ambiguous
    n_like = int(stamp_like.sum())
    uncertain_share = None if n_like == 0 else float(ambiguous.sum()) / n_like
    stats = {"stamp_like_pixels": n_like, "deletable_pixels": int(deletable.sum()),
             "uncertain_share": None if uncertain_share is None else round(uncertain_share, 6),
             "pen_pixels_p50": int((p_pen >= 0.5).sum()), "hidden_pixels_p50": int((p_hidden >= 0.5).sum()),
             "ambiguous_predicted_overlap_or_hidden": int((stamp_like & guard).sum()),
             "ambiguous_uncertain_only": int((stamp_like & ~confident & ~guard).sum())}
    if n_like < params.min_stamp_pixels:
        action, reasons = "none", ("no_stamp_predicted",)
    elif uncertain_share > params.max_uncertain_share or deletable.sum() < params.min_stamp_pixels // 3:
        action, reasons = "review", ("ink_roles_uncertain",)
    else:
        action, reasons = "delete", ("learned_stamp_segmentation",)
    return StampEstimate(stamp_mask=confident | stamp_like, ink_mask=ink, ambiguous_mask=ambiguous,
                         separability=None, reasons=reasons, action=action, paper_rgb=paper, stats=stats,
                         params=cp, method="learned-e006", estimator_name=ESTIMATOR_NAME,
                         estimator_version=ESTIMATOR_VERSION)


def params_record(params: LearnedParams) -> dict:
    return asdict(params)


def load_checkpoint(path, device: str = "cpu") -> tuple[UNet, dict]:
    ck = torch.load(path, map_location=device, weights_only=False)
    model = UNet(tuple(ck["channels"]))
    model.load_state_dict(ck["model"])
    return model.to(device).eval(), ck
