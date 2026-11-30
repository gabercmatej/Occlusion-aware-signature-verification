"""E007 synthetic generator: determinism, multilabel targets, clean counterparts, fonts, coverage.

Fictional pens only; no Mendeley image, checkpoint or customer file is read.
"""

import cv2
import numpy as np
import pytest

from osv.datasets import e007_synth as E
from osv.datasets.synthetic_fixtures import _pen_alpha

H, W = E.SIZE
NON_JPEG_SCENARIOS = [s for s, sp in E.E007_SCENARIOS.items() if "jpeg" not in sp.get("acq", ())]


def pen(seed=0):
    return _pen_alpha(np.random.default_rng(seed), 200, 400)


def test_constants_and_scenarios():
    assert E.GENERATOR_VERSION == "e007-0.1.0"
    assert E.HELDOUT_TYPEFACE == "hershey_triplex" and E.HELDOUT_TYPEFACE not in E.TRAIN_TYPEFACES
    assert set(E.TRAIN_TYPEFACES) | {E.HELDOUT_TYPEFACE} == set(E.TYPEFACES)
    assert not any("script" in t for t in E.TYPEFACES)
    required = {"txt_black_stamp_black_pen": "same_colour", "txt_blue_stamp_blue_pen": "same_colour",
                "txt_blue_stamp_black_pen": "different_colour", "txt_black_stamp_blue_pen": "role_reversed",
                "framed_red_stamp_blue_pen": "different_colour", "round_text_cyan_stamp_blue_pen": "similar_colour",
                "logo_blue_stamp_black_pen": "different_colour", "logo_black_stamp_black_pen": "same_colour",
                "print_form_black_pen": "printed_only", "print_form_blue_pen": "printed_only",
                "txt_gray_stamp_black_pen_printed_halftone": "acquisition",
                "txt_blue_stamp_blue_pen_photo": "acquisition", "un_blue_pen": "unstamped", "un_black_pen": "unstamped"}
    for name, grp in required.items():
        assert E.E007_SCENARIOS[name]["group"] == grp


def test_shapes_dtypes_and_meta():
    ex = E.train_example(pen(1), 3)
    assert ex.image.shape == (H, W, 3) and ex.image.dtype == np.uint8
    assert ex.targets.shape == (4, H, W) and ex.targets.dtype == bool
    for a in ex.alphas.values():
        assert a.shape == (H, W) and a.dtype == np.float32 and a.min() >= 0 and a.max() <= 1
    assert ex.meta["generator_version"] == E.GENERATOR_VERSION
    for k in ("elements", "typefaces", "acquisition", "stamp_colour", "print_colour"):
        assert k in ex.meta


def test_determinism():
    p = pen(2)
    a, b = E.train_example(p, 77), E.train_example(p, 77)
    assert np.array_equal(a.image, b.image) and np.array_equal(a.targets, b.targets) and a.meta == b.meta
    for sc in ("txt_blue_stamp_black_pen", "round_text_cyan_stamp_blue_pen", "txt_gray_stamp_black_pen_printed_halftone"):
        x = E.eval_case(p, sc, "alpha_over_scan", 5, "hershey_duplex")
        y = E.eval_case(p, sc, "alpha_over_scan", 5, "hershey_duplex")
        assert np.array_equal(x.image, y.image) and np.array_equal(x.targets, y.targets)


def test_pen_stays_labelled_under_interference_multilabel():
    p = pen(4)
    overlaps = 0
    for sc in ("txt_black_stamp_black_pen", "framed_red_stamp_blue_pen", "logo_blue_stamp_black_pen",
               "round_text_black_stamp_black_pen", "print_form_black_pen"):
        for mix in E.MIXTURES:
            for seed in range(4):
                ex = E.eval_case(p, sc, mix, seed, "aileron")
                cl = E.clean_counterpart(p, sc, mix, seed, "aileron")
                assert np.array_equal(ex.pen, cl.pen)  # the pen target is never relabelled by an overlap
                both = ex.pen & (ex.stamp | ex.print_)
                overlaps += int(both.any())
    assert overlaps >= 20  # overlap is common, so the above is a real test


def test_clean_counterpart_matches_away_from_interference():
    p = pen(6)
    for sc in NON_JPEG_SCENARIOS:
        for mix in E.MIXTURES:
            tf = E.TRAIN_TYPEFACES[len(sc) % len(E.TRAIN_TYPEFACES)]
            ex, cl = E.eval_case(p, sc, mix, 9, tf), E.clean_counterpart(p, sc, mix, 9, tf)
            assert np.array_equal(ex.pen, cl.pen)
            assert not cl.stamp.any() and not cl.print_.any() and not cl.hidden.any()
            assert cl.alphas["stamp"].max() == 0 and cl.alphas["print"].max() == 0
            assert cl.meta["acquisition"] == ex.meta["acquisition"]
            interf = np.maximum(ex.alphas["stamp"], ex.alphas["print"]) > 0.02
            near = cv2.dilate(interf.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0  # > 6 px away is "far"
            diff = np.abs(ex.image.astype(int) - cl.image.astype(int)).max(-1)
            assert diff[~near].max(initial=0) <= 1, (sc, mix)  # stated bound: at most one grey level
            if interf.any():
                assert diff[interf & (ex.alphas["stamp"] + ex.alphas["print"] > 0.5)].max() > 20


def test_unstamped_controls_have_no_interference():
    for sc in ("un_blue_pen", "un_black_pen"):
        ex = E.eval_case(pen(1), sc, "multiplicative", 1, "aileron")
        assert not ex.stamp.any() and not ex.print_.any() and ex.pen.any()
        assert ex.meta["elements"] == []


def test_acquisition_applied_identically_to_case_and_counterpart():
    sc = "txt_gray_stamp_black_pen_printed_halftone"
    ex = E.eval_case(pen(1), sc, "multiplicative", 4, "aileron")
    cl = E.clean_counterpart(pen(1), sc, "multiplicative", 4, "aileron")
    assert ex.meta["acquisition"] == cl.meta["acquisition"] == ["halftone"]
    rng = lambda: np.random.default_rng([4, 4242])  # noqa: E731
    assert E.draw_acquisition(rng(), ("halftone",)) == E.draw_acquisition(rng(), ("halftone",))
    flat = np.full((64, 96, 3), 240, np.uint8)
    flat[:, :48] = 140  # mid-grey half beside white paper
    p = E.draw_acquisition(np.random.default_rng(0), ("halftone",))
    assert np.array_equal(E.acquisition(flat, p), E.acquisition(flat, p))
    assert E.acquisition(flat, p)[:, :48].std() > 20  # a mid-grey is turned into dots
    assert E.acquisition(flat, E.draw_acquisition(np.random.default_rng(0), ())) is flat


def test_acquisition_effects_change_image():
    img = E.eval_case(pen(1), "un_black_pen", "multiplicative", 3, "aileron").image
    for kind in E.ACQ_KINDS:
        out = E.acquisition(img, E.draw_acquisition(np.random.default_rng(1), (kind,)))
        assert out.shape == img.shape and out.dtype == np.uint8 and not np.array_equal(out, img), kind


@pytest.mark.parametrize("typeface", E.TYPEFACES)
def test_every_typeface_renders_letters(typeface):
    for text in ("HELLO", "Wmxyz: 1234"):
        m = E.text_mask(text, typeface, 20, 0.8)
        assert m.shape[0] >= 20 * E._SS * 0.7 and m.shape[1] > m.shape[0]
        assert (m > 127).mean() > 0.05
        n, *_ = cv2.connectedComponentsWithStats((m > 127).astype(np.uint8))
        assert n - 1 >= 3  # several separate glyphs, not a blob or a bar
    wide = E.text_mask("WWWWWWWWWWWW", typeface, 40, 1.0, max_w=100)
    assert wide.shape[1] <= 100 * E._SS


@pytest.mark.parametrize("typeface", E.TYPEFACES)
@pytest.mark.parametrize("element", list(E.STAMP_ELEMENTS) + ["printed"])
def test_each_element_nonblank_for_each_typeface(element, typeface):
    fn = E.printed_alpha if element == "printed" else E.STAMP_ELEMENTS[element]
    p = E.place_pen(pen(2), np.random.default_rng(1))
    total = 0
    for seed in range(3):
        a = fn(np.random.default_rng(seed), H, W, p, typeface)
        assert a.shape == (H, W) and a.dtype == np.float32 and 0 <= a.min() and a.max() <= 1
        total += int((a >= E.MASK_T).sum())
        if element in ("text", "framed", "logo"):
            assert (a >= E.MASK_T).sum() > 150, (element, typeface, seed)
            n, *_ = cv2.connectedComponentsWithStats((a >= 0.3).astype(np.uint8))
            assert n - 1 >= 3  # letters (or letters plus a mark), not one blob
    assert total > 300, (element, typeface)
    if element == "printed":  # a form label ending in ':' plus a rule: several glyph components
        a = E.printed_alpha(np.random.default_rng(0), H, W, p, typeface, style="form")
        n, *_ = cv2.connectedComponentsWithStats((a >= 0.25).astype(np.uint8))
        assert n - 1 >= 4


def test_elements_overlap_pen_in_most_cases():
    hits, total = 0, 0
    for k, el in enumerate(E.STAMP_ELEMENTS):
        for seed in range(25):
            p = E.place_pen(pen(seed), np.random.default_rng(seed))
            a = E.STAMP_ELEMENTS[el](np.random.default_rng([seed, k]), H, W, p, "aileron")
            hits += int(((a >= 0.3) & (p >= 0.5)).any())
            total += 1
    assert hits / total > 0.6


def test_training_typefaces_and_no_script_fonts():
    p = pen(3)
    used = set()
    for s in range(200):
        used.update(E.train_example(p, s).meta["typefaces"])
    assert E.HELDOUT_TYPEFACE not in used and used <= set(E.TRAIN_TYPEFACES)
    assert used == set(E.TRAIN_TYPEFACES)
    assert not any(t.endswith("script") or "script" in t for t in used)
    with pytest.raises(ValueError):
        E.eval_case(p, "un_black_pen", "multiplicative", 1, "hershey_script_simplex")


def test_training_distribution_covers_everything():
    p = pen(5)
    metas = [E.train_example(p, s).meta for s in range(200)]
    els = {e for m in metas for e in m["elements"]}
    assert els == {"text", "framed", "round_text", "logo", "printed"}
    stamped = [m for m in metas if m["stamped"]]
    assert sum(m["stamp_colour"] in ("black", "gray") for m in stamped) / len(stamped) >= 0.30
    assert sum(m["stamp_same_as_pen"] for m in stamped) / len(stamped) >= 0.15
    cleans = [m for m in metas if m["clean_control"]]
    assert 0.08 <= len(cleans) / len(metas) <= 0.25
    assert all(not m["elements"] for m in cleans)
    assert 0.8 <= sum(not m["clean_control"] for m in metas) / len(metas) <= 0.95
    acq = {k for m in metas for k in m["acquisition"]}
    assert acq == set(E.ACQ_KINDS)
    assert 0.2 <= sum(bool(m["acquisition"]) for m in metas) / len(metas) <= 0.5
    assert any(m["print_colour"] == "blue" for m in metas if m["printed"])
    assert any(m["stamped"] and m["printed"] for m in metas) and any(len(m["elements"]) >= 2 for m in metas)


def test_clean_control_targets_are_empty_of_interference():
    p = pen(5)
    seen = 0
    for s in range(120):
        ex = E.train_example(p, s)
        if ex.meta["clean_control"]:
            seen += 1
            assert not ex.stamp.any() and not ex.print_.any() and not ex.hidden.any()
    assert seen > 5


def test_eval_plan_typeface_allocation():
    insts = [{"writer": f"w{i}", "path": f"p{i}", "sha256": f"h{i}"} for i in range(12)]
    sel, diag = E.eval_plan(insts, "selection"), E.eval_plan(insts, "diagnostic")
    assert len(sel) == len(diag) == 12 * len(E.E007_SCENARIOS)
    for plan in (sel, diag):
        for c in plan:
            assert set(c) >= {"instance", "writer", "path", "sha256", "scenario", "mixture", "typeface", "seed"}
            assert c["mixture"] == E.MIXTURES[c["instance"] % 2]
    assert {c["typeface"] for c in sel} <= set(E.TRAIN_TYPEFACES)
    assert [sel[i * len(E.E007_SCENARIOS)]["typeface"] for i in range(6)] == [E.TRAIN_TYPEFACES[i % 5] for i in range(6)]
    for c in diag:
        i = c["instance"]
        if i % 2:
            assert c["typeface"] == E.HELDOUT_TYPEFACE
        else:
            assert c["typeface"] == E.TRAIN_TYPEFACES[(i // 2) % 5]
    assert sel[0]["seed"] == 6_000_000 and diag[0]["seed"] == 7_000_000
    assert diag[len(E.E007_SCENARIOS)]["seed"] == 7_000_000 + 10 + 1
    with pytest.raises(ValueError):
        E.eval_plan(insts, "train")


def test_allowed_writers_refuse_test_writers():
    splits = {"partitions": {"development": ["d1", "d2"], "validation": ["v1", "v2", "v3", "v4"], "test": ["t1", "t2"]}}
    roles = E.allowed_writers(splits)
    assert not ({"t1", "t2"} & {w for ws in roles.values() for w in ws})
    leaky = {"partitions": {"development": ["d1", "t1"], "validation": ["v1", "v2"], "test": ["t1"]}}
    with pytest.raises(RuntimeError):
        E.allowed_writers(leaky)
