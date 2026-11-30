"""E007 pipeline: matched recipes, exact clean counterparts, arm outputs, predeclared criteria (fictional data only).

No Mendeley image, checkpoint or customer file is read here.
"""

import numpy as np
import pytest

from osv.datasets import e006_synth as E6
from osv.datasets import e007_synth as E7
from osv.datasets.synthetic_fixtures import _pen_alpha

torch = pytest.importorskip("torch")

from osv.evaluation import e007 as EV  # noqa: E402
from osv.evaluation import e007_train as T  # noqa: E402


def pen_src(seed=0):
    return _pen_alpha(np.random.default_rng(seed), 300, 600)


def test_control_recipe_is_exactly_the_e006_recipe():
    src = pen_src()
    for seed in (1, 2, 3):
        a, b = T.recipe_example("control", src, seed), E6.train_example(src, seed)
        assert np.array_equal(a.image, b.image) and np.array_equal(a.targets, b.targets)


def test_candidate_recipe_mixes_e006_and_e007_by_a_fixed_index_coin():
    src = pen_src()
    kinds = []
    for seed in range(40):
        ex = T.recipe_example("candidate", src, seed)
        again = T.recipe_example("candidate", src, seed)
        assert np.array_equal(ex.image, again.image)  # deterministic per sample index
        is_e007 = ex.meta.get("generator_version") == E7.GENERATOR_VERSION
        if not is_e007:
            ref = E6.train_example(src, seed)
            assert np.array_equal(ex.image, ref.image)  # the other half is the unchanged E006 recipe
        kinds.append(is_e007)
    assert 8 <= sum(kinds) <= 32


def test_unknown_recipe_is_refused():
    with pytest.raises(ValueError):
        T.recipe_example("customer", pen_src(), 0)


@pytest.mark.parametrize("scenario", ["dc_red_stamp_black_pen", "unp_blue_pen_printed", "un_blue_pen"])
def test_e006_clean_counterpart_matches_case_pen_and_drops_interference(scenario):
    src = pen_src(3)
    ex = E6.eval_case(src, scenario, "multiplicative", "oval", 3_000_010)
    clean = EV.e006_clean_counterpart(src, scenario, "multiplicative", "oval", 3_000_010)
    assert np.array_equal(ex.targets[0], clean.targets[0])
    assert not clean.targets[1].any() and not clean.targets[2].any()
    if E6.SCENARIOS[scenario]["stamp"] is None and not E6.SCENARIOS[scenario].get("printed"):
        assert np.array_equal(ex.image, clean.image)


def _probs(h, w, pen=None, stamp=None):
    p = np.zeros((4, h, w), np.float32)
    if pen is not None:
        p[0][pen] = 0.9
    if stamp is not None:
        p[1][stamp] = 0.95
    return p


def test_arm_outputs_use_image_and_probs_only_and_a_keeps_all_ink_when_unchanged():
    src = pen_src(5)
    ex = E7.eval_case(src, "txt_black_stamp_black_pen", "multiplicative", 7_000_000, "aileron")
    h, w = ex.image.shape[:2]
    perfect = _probs(h, w, pen=ex.targets[0])
    probs = {"e006": _probs(h, w), "c_ctrl": perfect, "c": perfect}
    from osv.segmentation.learned_unet import LearnedParams
    img_before = ex.image.copy()
    outs = EV.arm_outputs(ex.image, probs, LearnedParams())
    assert np.array_equal(ex.image, img_before)
    keep_a, status_a, out_a = outs["A"]
    assert status_a.startswith("unchanged") and np.array_equal(out_a, ex.image)
    from osv.evaluation.e007_metrics import extraction_metrics
    m_a = extraction_metrics(ex, keep_a, "extracted")
    assert not m_a["isolated"] and m_a["stamp_residual"] > 0.9  # an unchanged image fails extraction
    assert outs["B"][1] == "no_signature_found"  # empty pen prediction -> refusal, never success
    m_c = extraction_metrics(ex, outs["C"][0], outs["C"][1])
    assert m_c["pen_retained"] > 0.99 and m_c["stamp_residual"] < 0.05


def test_residual_map_colours():
    src = pen_src(2)
    ex = E7.eval_case(src, "txt_blue_stamp_black_pen", "multiplicative", 7_000_000, "aileron")
    m = EV.residual_map(ex, np.zeros(ex.targets[0].shape, bool))
    assert (m[ex.targets[0]] == (230, 0, 0)).all()  # every pen pixel shown as lost


def _row(arm, iso, pen=1.0, set_="e007", group="same_colour", tf="trained"):
    return {"arm": arm, "isolated": iso, "pen_retained": pen, "set": set_, "group": group, "typeface_stratum": tf}


def test_criteria_follow_the_predeclared_rule():
    rows = []
    for i in range(10):
        rows += [_row("A", False, 1.0), _row("B", i < 2, 0.99), _row("C_ctrl", i < 3, 0.99), _row("C", i < 6, 0.99)]
        rows += [_row("B", False, 0.98, set_="e006"), _row("C", False, 0.97, set_="e006")]
        rows += [_row("B", False, 1.0, tf="heldout"), _row("C", i < 3, 0.99, tf="heldout")]
    c = EV.criteria(rows)
    assert c["S1"]["pass"] is True and c["S2"]["pass"] is True and c["S3"]["pass"] is True and c["S4"]["pass"] is True
    rows2 = [r | {"isolated": False} if r["arm"] == "C" else r for r in rows]
    assert EV.criteria(rows2)["S1"]["pass"] is False
