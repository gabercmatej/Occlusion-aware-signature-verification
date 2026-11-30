"""E007 extraction policy and metrics (fictional data only; no Mendeley, checkpoint or customer file)."""

from pathlib import Path

import numpy as np

from osv.datasets import e006_synth as E
from osv.evaluation.e007_metrics import extraction_metrics, oracle_keep, summarise, worst_cases
from osv.segmentation.extraction_policy import (POLICY_NAME, ExtractionParams, extract_signature,
                                                keep_from_deletion)

H, W = 64, 160
COLS = {"pen": (52, 72, 192), "stamp": (32, 32, 38), "print": (24, 24, 28)}


def bar(y0, y1, x0, x1):
    a = np.zeros((H, W), np.float32)
    a[y0:y1, x0:x1] = 1.0
    return a


def scene(with_print=True):
    pen = bar(15, 25, 5, 150)
    stamp = bar(0, 40, 60, 80)
    prn = bar(50, 55, 10, 120) if with_print else None
    return E.composite(pen, stamp, prn, COLS, "multiplicative", np.random.default_rng(3))


def oracle_probs(ex):
    p = np.zeros((4, H, W), np.float32)
    p[:] = ex.targets.astype(np.float32)
    return p


def test_keep_rule_and_pixel_preservation():
    ex = scene()
    before = ex.image.copy()
    r = extract_signature(ex.image, oracle_probs(ex))
    assert np.array_equal(ex.image, before)  # input not mutated
    assert r.status == "extracted" and not r.assisted and r.stats["mode"] == "automatic"
    assert r.policy_name == POLICY_NAME
    assert not (r.keep_mask & ~r.ink_mask).any() and (r.keep_mask & ~ex.targets[0]).sum() == 0
    assert (r.keep_mask & ex.targets[0]).sum() > 0.9 * (r.ink_mask & ex.targets[0]).sum()
    assert np.array_equal(r.output[r.keep_mask], ex.image[r.keep_mask])  # original values
    assert r.output.dtype == np.uint8
    gone = r.removed_mask
    assert gone.any() and not (gone & r.keep_mask).any()
    # removed pixels are painted with a paper-like colour, much brighter than the ink
    assert r.output[gone].mean() > 200 and ex.image[gone].mean() < r.output[gone].mean()
    # mixed pixels: kept pen under the stamp
    assert r.mixed_mask.any() and not (r.mixed_mask & ~r.keep_mask).any()


def test_threshold_boundary():
    ex = scene(False)
    p = oracle_probs(ex)
    p[0][ex.targets[0]] = 0.49
    assert extract_signature(ex.image, p).status == "no_signature_found"
    p[0][ex.targets[0]] = 0.5
    assert extract_signature(ex.image, p).status == "extracted"


def test_no_signature_found_is_a_failure_in_metrics():
    ex = scene()
    p = oracle_probs(ex)
    p[0] = 0
    r = extract_signature(ex.image, p)
    assert r.status == "no_signature_found" and "no_signature_found" in r.reasons
    assert not r.keep_mask.any() and r.output.mean() > 200
    m = extraction_metrics(ex, r.keep_mask, r.status)
    assert m["empty"] and not m["isolated"] and m["pen_retained"] == 0.0


def test_assisted_mode_keeps_only_touching_components():
    pen = np.maximum(bar(20, 30, 5, 40), bar(20, 30, 100, 150))
    ex = E.composite(pen, None, None, COLS, "multiplicative", np.random.default_rng(1))
    p = oracle_probs(ex)
    auto = extract_signature(ex.image, p)
    assert not auto.assisted and auto.stats["mode"] == "automatic" and "assisted_user_region" not in auto.reasons
    assert auto.keep_mask[25, 120] and auto.keep_mask[25, 20]
    r = extract_signature(ex.image, p, assist_box=(0, 10, 50, 40))
    assert r.assisted and r.stats["mode"] == "assisted" and "assisted_user_region" in r.reasons
    assert r.assist_box == (0, 10, 50, 40) and r.status == "extracted"
    assert r.keep_mask[25, 20] and not r.keep_mask[25, 120]
    assert (r.keep_mask & ~auto.keep_mask).sum() == 0  # original keep pixels only
    assert r.output[25, 120].mean() > 200
    empty_box = extract_signature(ex.image, p, assist_box=(60, 0, 90, 64))
    assert empty_box.status == "no_signature_found" and empty_box.assisted


def test_assist_groups_across_small_gap():
    pen = np.maximum(bar(20, 30, 5, 40), bar(20, 30, 43, 80))  # 3 px gap
    ex = E.composite(pen, None, None, COLS, "multiplicative", np.random.default_rng(1))
    r = extract_signature(ex.image, oracle_probs(ex), assist_box=(0, 15, 20, 35))
    assert r.keep_mask[25, 60]


def test_metrics_oracle_and_keep_all_ink():
    ex = scene()
    m = extraction_metrics(ex, oracle_keep(ex))
    assert m["pen_retained"] == 1 and m["pen_skeleton_survival"] == 1
    assert m["stamp_residual"] == 0 and m["print_residual"] == 0 and m["isolated"] and not m["empty"]
    assert m["stamp_only_px"] > 0 and m["print_only_px"] > 0 and m["other_only_px"] == 0
    assert m["other_residual"] is None and m["mixed_kept_px"] > 0  # oracle keeps the mixed overlap
    assert m["kept_foreign_px"] == 0 and m["kept_precision"] == 1.0
    ink = ex.targets[:3].any(0)
    m2 = extraction_metrics(ex, ink)  # unchanged image
    assert m2["stamp_residual"] == 1 and m2["print_residual"] == 1 and not m2["isolated"]
    assert m2["kept_precision"] < 1
    m3 = extraction_metrics(ex, np.zeros_like(ink))  # empty output
    assert m3["empty"] and not m3["isolated"] and m3["kept_precision"] is None


def test_undefined_fractions_and_no_stamp_case():
    pen = bar(15, 25, 5, 150)
    ex = E.composite(pen, None, None, COLS, "multiplicative", np.random.default_rng(1))
    m = extraction_metrics(ex, oracle_keep(ex))
    assert m["stamp_residual"] is None and m["print_residual"] is None and m["isolated"]


def test_skeleton_survival_drops_when_stroke_cut():
    ex = scene()
    keep = oracle_keep(ex).copy()
    keep[:, 30:100] = False
    m = extraction_metrics(ex, keep)
    assert m["pen_skeleton_survival"] < 0.95 and m["pen_retained"] < 0.95 and not m["isolated"]


def test_keep_from_deletion():
    ex = scene()
    changed = ex.targets[1] & ~ex.targets[0]
    k = keep_from_deletion(ex.image, changed)
    ink_all = keep_from_deletion(ex.image, np.zeros_like(changed))
    assert (k == (ink_all & ~changed)).all() and ink_all.any() and not (k & changed).any()
    assert (ink_all & ex.targets[0]).sum() > 0


def _row(arm, group, **kw):
    base = dict(arm=arm, group=group, isolated=False, empty=False, status="extracted", pen_retained=None,
                pen_skeleton_survival=None, stamp_residual=None, print_residual=None)
    return base | kw


def test_summarise_and_worst_cases():
    rows = [_row("a", "g", isolated=True, pen_retained=1.0, pen_skeleton_survival=1.0, stamp_residual=0.0),
            _row("a", "g", pen_retained=0.8, pen_skeleton_survival=0.5, stamp_residual=1.0, print_residual=0.5),
            _row("a", "g", empty=True, status="no_signature_found", pen_retained=0.0, pen_skeleton_survival=0.0),
            _row("a", "g", pen_retained=None),
            _row("b", "g", isolated=True, pen_retained=0.96)]
    s = {(d["arm"], d["group"]): d for d in summarise(rows)}
    a = s[("a", "g")]
    assert a["n"] == 4 and a["isolated"] == 1 and a["isolated_rate"] == 0.25
    assert abs(a["pen_retained_mean"] - 0.6) < 1e-9 and a["pen_retained_median"] == 0.8 and a["pen_retained_n"] == 3
    assert a["pen_retained_lt_90"] == 2 and a["empty"] == 1 and a["no_signature_found"] == 1
    assert abs(a["pen_skeleton_survival_mean"] - 0.5) < 1e-9
    assert abs(a["stamp_residual_mean"] - 0.5) < 1e-9 and a["stamp_residual_n"] == 2
    assert a["print_residual_mean"] == 0.5 and a["print_residual_n"] == 1
    assert s[("b", "g")]["isolated_rate"] == 1.0
    w = worst_cases(rows, k=2)
    assert [r["pen_retained"] for r in w] == [0.0, 0.8]
    assert len(summarise(rows, by=("arm",))) == 2


def test_product_boundary():
    root = Path(__file__).resolve().parents[1] / "src" / "osv"
    allowed = {root / "segmentation" / "extraction_policy.py"}
    offenders = []
    for f in root.rglob("*.py"):
        if f in allowed or (root / "evaluation") in f.parents:
            continue
        if "extraction_policy" in f.read_text():
            offenders.append(str(f.relative_to(root)))
    assert offenders == []
    for name in ("cli.py", "cleaning.py"):
        assert "extraction_policy" not in (root / name).read_text()
