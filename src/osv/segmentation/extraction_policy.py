"""E007 experimental signature-EXTRACTION policy. RESEARCH ONLY.

Goal: output only the handwritten signature on clean paper. Every ink pixel that is not
predicted to be pen is replaced by the paper colour; pixels predicted to be pen keep their
ORIGINAL values (no recolouring, no reconstruction). This is the opposite of the E006
stamp-deletion policy, which never touches pixels it is unsure about.

The product remover R-M1c must never import this module (enforced by a test). Only image and
probability maps are used or accepted: no reference signature, filename or ground truth.
Kept pixels that overlap predicted stamp/print are reported in ``mixed_mask``: deletion cannot
restore their true stroke colour.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from osv.segmentation.stamp_estimate import EstimatorParams, _luma, _paper_estimate

POLICY_NAME = "signature_extraction_e007"
POLICY_VERSION = "0.1.0"


@dataclass(frozen=True)
class ExtractionParams:
    t_keep: float = 0.5  # p_pen at or above: kept
    min_keep_pixels: int = 60  # fewer kept pixels -> no_signature_found
    assist_group_radius: int = 3  # dilation radius used to group keep pixels into strokes


@dataclass
class ExtractionResult:
    output: np.ndarray  # uint8 RGB
    keep_mask: np.ndarray
    removed_mask: np.ndarray  # ink & ~keep
    mixed_mask: np.ndarray  # keep & (p_stamp>=0.5 | p_print>=0.5)
    ink_mask: np.ndarray
    status: str  # "extracted" | "no_signature_found"
    reasons: tuple
    assisted: bool
    assist_box: tuple | None
    stats: dict
    policy_name: str = POLICY_NAME
    policy_version: str = POLICY_VERSION
    params: ExtractionParams = field(default_factory=ExtractionParams)


def _ink_and_paper(image_rgb: np.ndarray, probs: np.ndarray, paper_rgb):
    img = image_rgb.astype(np.float32)
    cp = EstimatorParams()
    paper = _paper_estimate(img, cp) if paper_rgb is None else paper_rgb
    darkness = np.clip(1.0 - _luma(img) / np.maximum(_luma(paper), 1.0), 0.0, 1.0)
    ink = (darkness >= cp.ink_darkness) | (probs[:3].max(0) >= 0.5)
    return ink, paper


def _paper_u8(paper: np.ndarray) -> np.ndarray:
    return np.clip(np.round(paper), 0, 255).astype(np.uint8)


def _assist_filter(keep: np.ndarray, box: tuple, radius: int) -> np.ndarray:
    h, w = keep.shape
    x0, y0, x1, y1 = box
    x0, x1 = sorted((int(x0), int(x1)))
    y0, y1 = sorted((int(y0), int(y1)))
    in_box = np.zeros((h, w), bool)
    in_box[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = True
    if radius > 0:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))
        grouped = cv2.dilate(keep.astype(np.uint8), k)
    else:
        grouped = keep.astype(np.uint8)
    n, lab = cv2.connectedComponents(grouped, connectivity=8)
    hit = np.unique(lab[keep & in_box])
    hit = hit[hit > 0]
    return keep & np.isin(lab, hit)


def extract_signature(image_rgb: np.ndarray, probs: np.ndarray, params: ExtractionParams = ExtractionParams(),
                      paper_rgb: np.ndarray | None = None, assist_box: tuple | None = None) -> ExtractionResult:
    """Keep predicted-pen ink with original values; paint everything else paper colour."""
    ink, paper = _ink_and_paper(image_rgb, probs, paper_rgb)
    p_pen, p_stamp, p_print = probs[0], probs[1], probs[2]
    keep = ink & (p_pen >= params.t_keep)
    reasons = []
    assisted = assist_box is not None
    n_auto = int(keep.sum())
    if assisted:
        keep = _assist_filter(keep, tuple(assist_box), params.assist_group_radius)
        reasons.append("assisted_user_region")
    paper_u8 = _paper_u8(paper)
    n_keep = int(keep.sum())
    if n_keep < params.min_keep_pixels:
        status = "no_signature_found"
        reasons.append("no_signature_found")
        keep = np.zeros_like(keep)
        output = paper_u8.copy()
    else:
        status = "extracted"
        output = np.where(keep[..., None], image_rgb, paper_u8).astype(np.uint8)
    mixed = keep & ((p_stamp >= 0.5) | (p_print >= 0.5))
    stats = {"mode": "assisted" if assisted else "automatic", "ink_px": int(ink.sum()), "keep_px": int(keep.sum()),
             "keep_px_before_assist": n_auto, "removed_px": int((ink & ~keep).sum()), "mixed_px": int(mixed.sum())}
    return ExtractionResult(output=output, keep_mask=keep, removed_mask=ink & ~keep, mixed_mask=mixed, ink_mask=ink,
                            status=status, reasons=tuple(reasons), assisted=assisted,
                            assist_box=None if not assisted else tuple(int(v) for v in assist_box),
                            stats=stats, params=params)


def keep_from_deletion(image_rgb: np.ndarray, changed_mask: np.ndarray, paper_rgb: np.ndarray | None = None) -> np.ndarray:
    """Keep mask of a deletion-style output (E006 policy): ink that was not changed."""
    img = image_rgb.astype(np.float32)
    cp = EstimatorParams()
    paper = _paper_estimate(img, cp) if paper_rgb is None else paper_rgb
    darkness = np.clip(1.0 - _luma(img) / np.maximum(_luma(paper), 1.0), 0.0, 1.0)
    return (darkness >= cp.ink_darkness) & ~changed_mask.astype(bool)
