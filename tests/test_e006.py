"""E006: overlap supervision, split separation, model shapes, estimator boundaries (fictional data only).

No Mendeley image, checkpoint or customer file is read here. Torch-dependent tests are skipped
when PyTorch is not installed (it is optional; the classical product does not need it).
"""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from osv.datasets import e006_synth as E
from osv.datasets.synthetic_fixtures import _pen_alpha


def fictional_pen(seed=0, size=E.SIZE):
    return _pen_alpha(np.random.default_rng(seed), *size)


def bar(h, w, y0, y1, x0, x1):
    a = np.zeros((h, w), np.float32)
    a[y0:y1, x0:x1] = 1.0
    return a


COLS = {"pen": (52, 72, 192), "stamp": (32, 32, 38), "print": (24, 24, 28)}


# ---------------------------------------------------------------- overlap labels

def test_overlap_is_multilabel_not_last_layer_wins():
    h, w = 64, 128
    pen, stamp = bar(h, w, 20, 30, 0, w), bar(h, w, 0, h, 50, 70)
    for mix in E.MIXTURES:
        ex = E.composite(pen, stamp, None, COLS, mix, np.random.default_rng(1))
        both = ex.targets[0] & ex.targets[1]
        assert both[20:30, 50:70].all(), mix  # the pen stays labelled under the stamp
        assert not ex.targets[2].any()


def test_hidden_only_under_opaque_over_layers():
    h, w = 64, 128
    pen, stamp = bar(h, w, 20, 30, 0, w), bar(h, w, 0, h, 50, 70)
    ex = E.composite(pen, stamp, None, COLS, "multiplicative", np.random.default_rng(1))
    assert not ex.hidden.any()  # densities add: nothing hidden
    seen = set()
    for s in range(20):
        ex = E.composite(pen, stamp, None, COLS, "alpha_over_scan", np.random.default_rng(s))
        order = ex.meta["layer_order"]
        seen.add(order)
        assert not (ex.hidden & ~(ex.targets[0] & ex.targets[1])).any()  # hidden only where layers overlap
        if order.startswith("stamp_over"):
            assert ex.hidden[20:30, 50:70].mean() > 0.9  # stamp opacity 0.70-0.90 -> pen hidden
            assert np.allclose(ex.visible["pen"][22:28, 52:68], ex.visible["pen"][22:28, 52:68].clip(max=0.3))
        else:  # pen on top: the pen stays visible; the stamp beneath it is what is hidden
            assert (ex.visible["pen"][22:28, 52:68] > 0.9).all()
            assert (ex.visible["stamp"][22:28, 52:68] < 0.1).all()
    assert len(seen) == 2


def test_eval_role_swap_pairs_share_geometry():
    src = fictional_pen(3, (200, 400))
    for a, b in E.ROLE_SWAP_PAIRS:
        for fam in E.FAMILIES:
            x = E.eval_case(src, a, "alpha_over_scan", fam, 11)
            y = E.eval_case(src, b, "alpha_over_scan", fam, 11)
            assert np.array_equal(x.targets[:3], y.targets[:3])
            assert x.meta["colours"]["pen"] != y.meta["colours"]["pen"]


def test_generation_is_deterministic():
    src = fictional_pen(5, (200, 400))
    a, b = E.train_example(src, 42), E.train_example(src, 42)
    assert np.array_equal(a.image, b.image) and np.array_equal(a.targets, b.targets)
    assert a.image.shape == (*E.SIZE, 3) and a.targets.shape == (4, *E.SIZE)


def test_training_never_uses_withheld_family():
    src = fictional_pen(5, (200, 400))
    fams = {E.train_example(src, s).meta["family"] for s in range(60)}
    assert E.HELDOUT_FAMILY not in fams and fams <= set(E.TRAIN_FAMILIES) | {"none"}


def test_pen_alpha_from_scan_is_label_estimate():
    img = np.full((50, 80, 3), 250, np.uint8)
    img[20:24, 10:70] = (40, 50, 160)
    img[30, 10:70] = 200  # faint
    a = E.pen_alpha_from_scan(img)
    assert a[21, 30] == 1.0 and a[5, 5] == 0.0 and 0 < a[30, 30] < 0.5


# ---------------------------------------------------------------- split separation

def fake_splits():
    return {"partitions": {"development": [f"d{i}" for i in range(10)],
                           "validation": [f"v{i}" for i in range(9)], "test": [f"t{i}" for i in range(5)]}}


def test_validation_split_is_deterministic_disjoint_and_complete():
    s = fake_splits()
    a, b = E.allowed_writers(s), E.allowed_writers(s)
    assert a == b
    assert not set(a["selection"]) & set(a["diagnostic"])
    assert set(a["selection"]) | set(a["diagnostic"]) == set(s["partitions"]["validation"])
    assert set(a["train"]) == set(s["partitions"]["development"])
    assert "test" not in a and not any(w.startswith("t") for v in a.values() for w in v)


def test_test_writer_leak_is_refused():
    s = fake_splits()
    s["partitions"]["development"].append("t0")
    with pytest.raises(RuntimeError, match="test writers"):
        E.allowed_writers(s)


def test_instances_only_from_requested_writers():
    man = {"records": [{"writer": w, "excluded": None, "path": f"{w}/{i}.png", "sha256": f"{w}{i}"}
                       for w in ("d0", "v0", "t0") for i in range(3)]
                      + [{"writer": "v0", "excluded": "duplicate_within_writer", "path": "v0/x.png", "sha256": "x"}]}
    got = E.instances(man, ["v0"], 2, "salt")
    assert len(got) == 2 and all(g["writer"] == "v0" and g["sha256"] != "x" for g in got)


def test_selection_plan_excludes_withheld_family_and_pairs_share_family():
    insts = [{"writer": f"v{i}", "path": f"v{i}/1.png", "sha256": str(i)} for i in range(6)]
    sel, diag = E.eval_plan(insts, "selection"), E.eval_plan(insts, "diagnostic")
    assert E.HELDOUT_FAMILY not in {c["family"] for c in sel}
    assert E.HELDOUT_FAMILY in {c["family"] for c in diag}
    assert not {c["seed"] for c in sel} & {c["seed"] for c in diag}
    idx = {(c["instance"], c["mixture"], c["scenario"]): c for c in diag}
    for (i, m, s), c in idx.items():
        for a, b in E.ROLE_SWAP_PAIRS:
            if s == a:
                assert idx[(i, m, b)]["family"] == c["family"] and idx[(i, m, b)]["seed"] == c["seed"]


# ---------------------------------------------------------------- metrics

def test_skeleton_survival_ignores_retained_stamp_ink():
    from osv.evaluation.e006 import case_metrics
    h, w = 64, 128
    pen, stamp = bar(h, w, 20, 26, 10, 110), bar(h, w, 15, 31, 10, 110)
    ex = E.composite(pen, stamp, None, COLS, "multiplicative", np.random.default_rng(0))
    changed = ex.targets[0].copy()  # every pen pixel deleted, stamp pixels around them kept
    m = case_metrics(ex, changed, np.zeros((h, w), bool), np.zeros((h, w), bool))
    assert m["pen_loss"] == 1.0 and m["pen_skeleton_survival"] == 0.0
    m0 = case_metrics(ex, np.zeros((h, w), bool), np.zeros((h, w), bool), np.zeros((h, w), bool))
    assert m0["pen_loss"] == 0.0 and m0["pen_skeleton_survival"] == 1.0 and m0["stamp_only_removed"] == 0.0


# ---------------------------------------------------------------- torch-optional product

def test_classical_product_does_not_import_torch():
    code = "import sys, osv.cli, osv.cleaning, osv.verification.compare; print('torch' in sys.modules)"
    import os
    import osv
    src = str(Path(osv.__file__).resolve().parent.parent)
    env = {**os.environ, "PYTHONPATH": src}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env)
    assert out.stdout.strip() == "False"


def test_learned_estimator_is_not_a_product_method():
    from osv.cleaning import METHODS
    assert set(METHODS) == {"chroma", "optical-density"}


# ---------------------------------------------------------------- model and estimator (torch)

torch = pytest.importorskip("torch")


def test_unet_shapes_and_size():
    from osv.segmentation.learned_unet import UNet, n_parameters, predict
    m = UNet()
    assert 1_000_000 <= n_parameters(m) <= 2_000_000
    for h, w in ((256, 512), (101, 333)):
        p = predict(m, np.full((h, w, 3), 240, np.uint8))
        assert p.shape == (4, h, w) and p.min() >= 0 and p.max() <= 1


def _probs(h, w, pen=None, stamp=None, hidden=None):
    p = np.zeros((4, h, w), np.float32)
    for i, m in enumerate((pen, stamp, None, hidden)):
        if m is not None:
            p[i][m] = 0.99
    return p


def test_estimator_keeps_overlap_and_hidden_ambiguous_and_product_applies_nothing():
    from osv.cleaning import clean_image  # noqa: F401  (product entry point, for contrast)
    from osv.evaluation.proposal_controls import apply_proposal_for_evaluation
    from osv.preprocessing.stamp_removal import remove_stamp
    from osv.segmentation.learned_unet import ESTIMATOR_NAME, LearnedParams, estimate_from_probs
    h, w = 64, 160
    pen = bar(h, w, 28, 34, 0, w) > 0
    stamp = bar(h, w, 10, 54, 40, 120) > 0
    hidden = np.zeros((h, w), bool)
    hidden[28:34, 100:120] = True
    ex = E.composite(pen.astype(np.float32), stamp.astype(np.float32), None, COLS, "multiplicative",
                     np.random.default_rng(0))
    est = estimate_from_probs(ex.image, _probs(h, w, pen & ~hidden, stamp, hidden), LearnedParams(min_stamp_pixels=50))
    assert est.estimator_name == ESTIMATOR_NAME and est.method == "learned-e006"
    assert est.ambiguous_mask[pen & stamp].all()  # predicted overlap is never deletable
    assert est.ambiguous_mask[hidden & stamp].all()  # hidden ink is never deletable
    assert est.action == "delete"
    prod = remove_stamp(ex.image, est)
    assert prod.status == "review" and "ink_roles_not_established" in prod.reasons
    assert np.array_equal(prod.cleaned, ex.image) and prod.proposed_intervention_mask.any()
    ev = apply_proposal_for_evaluation(ex.image, est)
    changed = ev.change_map > 0
    assert changed.any() and not (changed & pen).any()
    assert not (changed & ~(est.stamp_mask & ~est.ambiguous_mask)).any()
    assert np.array_equal(ev.cleaned[~changed], ex.image[~changed])  # outside the intervention: input pixels


def test_estimator_uncertainty_goes_to_review():
    from osv.segmentation.learned_unet import LearnedParams, estimate_from_probs
    h, w = 64, 160
    stamp = bar(h, w, 10, 54, 40, 120) > 0
    img = np.full((h, w, 3), 240, np.uint8)
    img[stamp] = 60
    p = np.zeros((4, h, w), np.float32)
    p[1][stamp] = 0.6  # stamp-like but never confident
    est = estimate_from_probs(img, p, LearnedParams(min_stamp_pixels=50))
    assert est.action == "review" and est.ambiguous_mask[stamp].all()
    assert est.stats["ambiguous_uncertain_only"] == int(stamp.sum())
    est = estimate_from_probs(np.full((h, w, 3), 240, np.uint8), np.zeros((4, h, w), np.float32))
    assert est.action == "none"
