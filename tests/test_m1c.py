"""M1c: ink-role reversal (coloured handwriting over a neutral stamp or printed content).

Synthetic only, development seeds. Ground truth is read *after* cleaning, to measure; the
cleaners receive only the image (and, where stated, a reviewer rectangle).

Finding reproduced here (28 November 2026, after the private customer-scan audit): both
estimators authorise deletion when a near-neutral ink population is connected to the chromatic
one, and then call the chromatic population "stamp". That evidence is the same when the roles
are swapped, so coloured handwriting crossing a black or gray stamp, or crossing a printed rule,
is deleted and reported ``cleaned``. No image-only rule that separates the roles was found.

Since remover 0.3.0 (R-M1c, owner decision 28 November 2026) the product never applies a
deletion. The tests are therefore split:

* **Estimator proposals** (evaluation-only path ``clean_image_for_evaluation``): the role
  confusion is a property of the estimators and is *not* fixed. Those regressions stay strict
  expected failures until a role-aware estimator passes.
* **Protected product output** (``clean_image``): no handwriting pixel changes, output equals
  input, the proposal is kept as ``proposed_intervention_mask`` with reason
  ``ink_roles_not_established``, and no damaging case is reported ``cleaned``. These pass.
"""

import hashlib
import inspect

import cv2
import numpy as np
import pytest

from osv.cleaning import METHODS, clean_image
from osv.datasets.synthetic_matrix import (
    ALL_SCENARIOS, DEV_SEEDS, MIXTURES, ROLE_SCENARIOS, SCENARIOS, make_case, matrix_cases,
)
from osv.evaluation.cleaning_metrics import stamp_support_with_margin
from osv.evaluation.proposal_controls import clean_image_for_evaluation

DEV = DEV_SEEDS[:5]


def geoms(scenario):
    return ("round", "rect") if ALL_SCENARIOS[scenario]["stamp"] is not None else ("none",)


def cases(scenario):
    return [(m, g, s) for m in MIXTURES for g in geoms(scenario) for s in DEV]


def dilate(mask, r):
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    return cv2.dilate(mask.astype(np.uint8), k).astype(bool)


# ---------------------------------------------------------------- generator

def test_existing_matrix_cases_unchanged():
    """Adding the role scenarios must not change any M1b case. Hash of the HEAD 995d4de generator,
    computed in the project .venv (old and new generators compared directly before recording)."""
    h = hashlib.sha256()
    for c in matrix_cases(DEV_SEEDS[:3]):
        f = make_case(*c)
        for a in (f.image, f.pen_mask, f.stamp_mask, f.mark_mask):
            h.update(a.tobytes())
    assert h.hexdigest() == "f3f5ae71a61ce715325f423f378032e40d94e767d46cc4100998e7bcdfa7ff9a"


def test_role_scenarios_are_a_separate_registry():
    assert not set(ROLE_SCENARIOS) & set(SCENARIOS)
    assert {c[0] for c in matrix_cases(DEV)} == set(SCENARIOS)


@pytest.mark.parametrize("swapped,control", [
    ("blue_pen_black_stamp", "blue_stamp_black_pen"),
    ("blue_pen_black_stamp_printed", "blue_stamp_black_pen_printed"),
])
@pytest.mark.parametrize("geometry", ["round", "rect"])
def test_role_swap_pairs_share_geometry(swapped, control, geometry):
    """Paired cases: identical pen and stamp shapes, only the ink roles differ."""
    for s in DEV:
        a = make_case(swapped, "multiplicative", geometry, s)
        b = make_case(control, "multiplicative", geometry, s)
        assert np.array_equal(a.pen_mask, b.pen_mask) and np.array_equal(a.stamp_mask, b.stamp_mask)
        assert np.array_equal(a.mark_mask, b.mark_mask)


def test_role_reversed_inks_are_coloured_pen_and_neutral_stamp():
    for name, spec in ROLE_SCENARIOS.items():
        if spec["group"] != "role_reversed":
            continue
        pen, stamp = np.array(spec["pen"]), np.array(spec["stamp"])
        assert pen.max() - pen.min() >= 90, name  # clearly chromatic handwriting
        assert stamp.max() - stamp.min() <= 6, name  # near-neutral stamp


@pytest.mark.parametrize("scenario", [s for s, v in ROLE_SCENARIOS.items() if v.get("printed")])
def test_printed_content_touches_handwriting(scenario):
    for m, g, s in cases(scenario):
        f = make_case(scenario, m, g, s)
        assert f.mark_mask.any()
        assert (f.mark_mask & dilate(f.pen_mask, 1)).any(), (m, g, s)
        assert f.meta["mark"]["printed"] == "rule_and_text_row"


def test_deterministic():
    a = make_case("blue_pen_black_stamp_printed", "alpha_over_scan", "rect", 3)
    b = make_case("blue_pen_black_stamp_printed", "alpha_over_scan", "rect", 3)
    assert np.array_equal(a.image, b.image) and a.meta == b.meta


def test_cleaner_interface_takes_no_truth():
    assert list(inspect.signature(clean_image).parameters) == ["image_rgb", "method", "stamp_region"]
    for fn in METHODS.values():
        assert list(inspect.signature(fn).parameters) == ["image_rgb", "stamp_region"]


# ---------------------------------------------------------------- integrity on every role case

@pytest.mark.parametrize("path", [clean_image, clean_image_for_evaluation], ids=["product", "proposal"])
@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("scenario", list(ROLE_SCENARIOS))
def test_integrity_invariants(method, scenario, path):
    """Holds today and must keep holding: review returns the input exactly; rejected proposals
    are kept apart from actual interventions; changes only where the intervention says."""
    for m, g, s in cases(scenario):
        f = make_case(scenario, m, g, s)
        before = f.image.copy()
        est, res = path(f.image, method)
        assert np.array_equal(f.image, before)
        changed = res.change_map > 0
        assert np.array_equal((res.cleaned != f.image).any(axis=2), changed)
        assert not (changed & ~res.intervention_mask).any()
        assert not (res.intervention_mask & res.proposed_intervention_mask).any()
        if res.status != "cleaned":
            assert np.array_equal(res.cleaned, f.image)
            assert not res.intervention_mask.any() and not changed.any()
        assert res.metrics["changed_pixels"] == int(changed.sum())


# ---------------------------------------------------------------- controls that must keep passing

FRINGE_XFAIL = pytest.mark.xfail(strict=True, reason=(
    "M1c finding: under alpha_over_scan, channel-misregistration colour fringes along black strokes "
    "and a long printed rule fall into the blue stamp-hue cluster; chroma deletes them (2-55 pen and "
    "up to ~300 printed pixels away from the stamp, dev seeds 0-4), i.e. thins neutral ink."))


@pytest.mark.parametrize("method,scenario", [
    pytest.param("chroma", "blue_stamp_black_pen_printed", marks=FRINGE_XFAIL),
    ("optical-density", "blue_stamp_black_pen_printed"),
    ("chroma", "red_stamp_black_pen_printed"),
    ("optical-density", "red_stamp_black_pen_printed"),
])
def test_control_neutral_pen_over_coloured_stamp_with_print(method, scenario):
    """Role-swapped control: the useful case still cleans and leaves handwriting away from the
    stamp untouched (estimator proposal, evaluation-only). This is the removal R-M1c gives up."""
    cleaned = 0
    for m, g, s in cases(scenario):
        f = make_case(scenario, m, g, s)
        _, res = clean_image_for_evaluation(f.image, method)
        away = f.pen_mask & ~stamp_support_with_margin(f)
        assert int(((res.change_map > 0) & away).sum()) == 0, (m, g, s)
        cleaned += res.status == "cleaned"
    assert cleaned >= len(cases(scenario)) // 2


# ---------------------------------------------------------------- reproduced failure (strict xfail)

ROLE_FAILURES = ["blue_pen_black_stamp", "blue_pen_gray_stamp", "violet_pen_black_stamp",
                 "blue_pen_black_stamp_printed", "blue_pen_printed_no_stamp"]


def damaging_cases(scenario, method, path=clean_image_for_evaluation):
    bad = []
    for m, g, s in cases(scenario):
        f = make_case(scenario, m, g, s)
        _, res = path(f.image, method)
        lost = int(((res.change_map > 0) & f.pen_mask).sum())
        if lost:
            bad.append((m, g, s, res.status, round(lost / int(f.pen_mask.sum()), 3)))
    return bad


@pytest.mark.xfail(strict=True, reason=(
    "M1c estimator limitation (not fixed by R-M1c): the deletion evidence (neutral ink connected "
    "to chromatic ink) is invariant under swapping ink roles; the proposal covers coloured "
    "handwriting over a neutral stamp or printed line. The product no longer applies it."))
@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("scenario", ROLE_FAILURES)
def test_coloured_handwriting_over_neutral_structure_not_deleted(method, scenario):
    assert damaging_cases(scenario, method) == []


@pytest.mark.xfail(strict=True, reason=(
    "M1c estimator limitation on an existing M1b scenario: colour jitter tints the black stamp "
    "(hue ~275-300 deg); chroma's proposal covers 5-16% of black handwriting. Not applied since R-M1c."))
def test_black_on_black_chroma_does_not_delete_handwriting():
    assert damaging_cases("black_stamp_black_pen", "chroma") == []


@pytest.mark.xfail(strict=True, reason="M1c estimator limitation: role-reversed proposals pass the remover's checks.")
@pytest.mark.parametrize("method", list(METHODS))
def test_role_reversal_proposal_never_passes_checks(method):
    reported = [(sc, m, g, s) for sc in ROLE_FAILURES for (m, g, s) in cases(sc)
                if clean_image_for_evaluation(make_case(sc, m, g, s).image, method)[1].status == "cleaned"]
    assert reported == []


# ---------------------------------------------------------------- protected product output (R-M1c)

PRODUCT_SCENARIOS = ROLE_FAILURES + ["black_stamp_black_pen", "blue_stamp_black_pen_printed",
                                     "red_stamp_black_pen_printed", "red_stamp_black_pen"]


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("scenario", PRODUCT_SCENARIOS)
def test_product_never_deletes_and_keeps_proposal(method, scenario):
    for m, g, s in cases(scenario):
        f = make_case(scenario, m, g, s)
        est, res = clean_image(f.image, method)
        _, prop = clean_image_for_evaluation(f.image, method)
        assert res.status != "cleaned"
        assert np.array_equal(res.cleaned, f.image)
        assert not res.intervention_mask.any() and not (res.change_map > 0).any()
        assert res.metrics["changed_pixels"] == 0 and res.metrics["proposal_applied"] is False
        if prop.status == "cleaned":  # a proposal the 0.2.0 remover would have applied
            assert res.status == "review" and "ink_roles_not_established" in res.reasons
            assert np.array_equal(res.proposed_intervention_mask, prop.intervention_mask)
            assert res.metrics["proposed_intervention_pixels"] == int(prop.intervention_mask.sum())
            assert res.metrics["proposed_changed_ink_fraction"] == prop.metrics["ink_fraction_changed"]
        else:  # existing review / no-op outcomes keep their meaning and reasons
            assert res.status == prop.status and res.reasons == prop.reasons
            assert np.array_equal(res.proposed_intervention_mask, prop.proposed_intervention_mask)
            assert "ink_roles_not_established" not in res.reasons


@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("scenario", ROLE_FAILURES + ["black_stamp_black_pen"])
def test_product_handwriting_not_deleted(method, scenario):
    assert damaging_cases(scenario, method, path=clean_image) == []


def test_product_ambiguity_not_unmasked():
    """R-M1c must not turn uncertainty into usable evidence: ambiguous/stamp masks are unchanged."""
    f = make_case("red_stamp_black_pen", "multiplicative", "round", 0)
    est, res = clean_image(f.image, "chroma")
    est2, _ = clean_image_for_evaluation(f.image, "chroma")
    assert np.array_equal(est.ambiguous_mask, est2.ambiguous_mask)
    assert np.array_equal(est.stamp_mask, est2.stamp_mask)
    assert res.metrics["ink_fraction_changed"] in (0.0, None)


# ---------------------------------------------------------------- no product bypass

PRODUCT_MODULES = ["osv/cli.py", "osv/cleaning.py", "osv/provenance.py", "osv/verification/compare.py",
                   "osv/verification/enrolment.py", "osv/preprocessing/stamp_removal.py"]


def test_product_modules_do_not_import_evaluation_proposals():
    from pathlib import Path
    import osv
    root = Path(osv.__file__).parent.parent
    for rel in PRODUCT_MODULES:
        text = (root / rel).read_text()
        if rel == "osv/cli.py":
            # measure-fixtures uses it on generated fictional fixtures only, never on a user image
            body = text.split("def cmd_clean", 1)[1].split("def cmd_make_fixture", 1)[0]
            assert "proposal" not in body.replace("proposed_intervention_pixels", "")
            continue
        imports = [ln for ln in text.splitlines() if ln.lstrip().startswith(("import ", "from "))]
        assert not any("proposal_controls" in ln for ln in imports), rel


def test_product_remover_has_no_bypass_parameter():
    from osv.preprocessing.stamp_removal import remove_stamp
    assert list(inspect.signature(remove_stamp).parameters) == ["image_rgb", "estimate"]
    assert list(inspect.signature(clean_image).parameters) == ["image_rgb", "method", "stamp_region"]


def test_cli_clean_writes_protected_output_and_proposal(tmp_path):
    import json
    from PIL import Image
    from osv.cli import main
    f = make_case("blue_pen_black_stamp", "multiplicative", "round", 0)
    src = tmp_path / "q.png"
    Image.fromarray(f.image).save(src)
    assert main(["clean", str(src), "--out", str(tmp_path / "o"), "--method", "chroma"]) == 0
    rep = json.loads((tmp_path / "o" / "report.json").read_text())
    assert rep["status"] == "review" and "ink_roles_not_established" in rep["reasons"]
    assert rep["metrics"]["changed_pixels"] == 0 and rep["metrics"]["proposed_intervention_pixels"] > 0
    assert rep["cleaner"]["remover"]["version"] == "0.3.0"
    out = np.array(Image.open(tmp_path / "o" / "cleaned.png"))
    assert np.array_equal(out, f.image)
    assert not np.array(Image.open(tmp_path / "o" / "intervention_mask.png")).any()
    assert np.array(Image.open(tmp_path / "o" / "proposed_intervention_mask.png")).any()
