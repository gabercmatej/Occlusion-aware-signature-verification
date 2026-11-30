"""E007 extraction metrics on exact synthetic pairs (RESEARCH ONLY).

All denominators come from the latent layer masks of the synthetic case. ``isolated`` is a
predeclared rule and must not be tuned after seeing results.
"""

from __future__ import annotations

import cv2
import numpy as np

from osv.evaluation.e006 import skeleton


def oracle_keep(ex) -> np.ndarray:
    """Representation-limit reference: perfect pen classification. Still keeps mixed overlap pixels."""
    return ex.targets[0].copy()


def _frac(num: np.ndarray, den: np.ndarray):
    d = int(den.sum())
    return None if d == 0 else float((num & den).sum()) / d


def extraction_metrics(ex, keep_mask: np.ndarray, status: str = "extracted") -> dict:
    keep = keep_mask.astype(bool)
    pen, stamp, prn, hidden = ex.targets
    pen_soft = ex.alphas["pen"] >= 0.25
    interference = stamp | prn
    stamp_only = stamp & ~pen_soft & ~prn
    print_only = prn & ~pen_soft & ~stamp
    other_only = stamp & prn & ~pen_soft
    sk = skeleton(pen)
    near = cv2.dilate((keep & pen).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    kept_px = int(keep.sum())
    foreign = int((keep & ~(ex.alphas["pen"] >= 0.1)).sum())
    m = {
        "pen_px": int(pen.sum()),
        "pen_retained": _frac(keep, pen),
        "pen_retained_overlap": _frac(keep, pen & interference),
        "pen_retained_non_overlap": _frac(keep, pen & ~interference),
        "pen_skeleton_survival": _frac(near, sk),
        "pen_hidden_px": int((pen & hidden).sum()),
        "stamp_only_px": int(stamp_only.sum()),
        "stamp_residual": _frac(keep, stamp_only),
        "print_only_px": int(print_only.sum()),
        "print_residual": _frac(keep, print_only),
        "other_only_px": int(other_only.sum()),
        "other_residual": _frac(keep, other_only),
        "kept_px": kept_px,
        "kept_foreign_px": foreign,
        "kept_precision": None if kept_px == 0 else 1.0 - foreign / kept_px,
        "mixed_kept_px": int((keep & pen & interference).sum()),
        "status": status,
    }
    m["empty"] = bool(kept_px == 0 or status != "extracted")

    def ok(v, n_key):  # residual small, or nothing of that kind to leave behind
        return m[n_key] == 0 or v is None or v <= 0.05

    m["isolated"] = bool(
        status == "extracted" and not m["empty"]
        and m["pen_retained"] is not None and m["pen_retained"] >= 0.95
        and m["pen_skeleton_survival"] is not None and m["pen_skeleton_survival"] >= 0.95
        and ok(m["stamp_residual"], "stamp_only_px") and ok(m["print_residual"], "print_only_px")
        and ok(m["other_residual"], "other_only_px"))
    return m


def _vals(rs, key):
    return [r[key] for r in rs if r.get(key) is not None]


def _mean(v):
    return None if not v else float(np.mean(v))


def summarise(rows: list[dict], by=("arm", "group")) -> list[dict]:
    groups: dict = {}
    for r in rows:
        groups.setdefault(tuple(r.get(k) for k in by), []).append(r)
    out = []
    for key in sorted(groups, key=lambda t: tuple(str(x) for x in t)):
        rs = groups[key]
        n = len(rs)
        iso = sum(bool(r["isolated"]) for r in rs)
        pr = _vals(rs, "pen_retained")
        d = dict(zip(by, key))
        d.update(n=n, isolated=iso, isolated_rate=iso / n,
                 pen_retained_mean=_mean(pr), pen_retained_median=float(np.median(pr)) if pr else None,
                 pen_retained_n=len(pr), pen_retained_lt_90=sum(v < 0.90 for v in pr),
                 pen_skeleton_survival_mean=_mean(_vals(rs, "pen_skeleton_survival")),
                 pen_skeleton_survival_n=len(_vals(rs, "pen_skeleton_survival")),
                 stamp_residual_mean=_mean(_vals(rs, "stamp_residual")), stamp_residual_n=len(_vals(rs, "stamp_residual")),
                 print_residual_mean=_mean(_vals(rs, "print_residual")), print_residual_n=len(_vals(rs, "print_residual")),
                 empty=sum(bool(r["empty"]) for r in rs),
                 no_signature_found=sum(r.get("status") == "no_signature_found" for r in rs))
        out.append(d)
    return out


def worst_cases(rows: list[dict], key: str = "pen_retained", k: int = 5) -> list[dict]:
    """k rows with the lowest defined ``key`` (rows where it is undefined are skipped)."""
    return sorted((r for r in rows if r.get(key) is not None), key=lambda r: r[key])[:k]
