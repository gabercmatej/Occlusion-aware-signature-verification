"""M1c: ink-role reversal (coloured handwriting over a neutral stamp or printed content).

Synthetic only, development seeds. Ground truth is read *after* cleaning, to measure; the
cleaners receive only the image (and, where stated, a reviewer rectangle).

Finding reproduced here (28 November 2026, after the private customer-scan audit): both
estimators authorise deletion when a near-neutral ink population is connected to the chromatic
one, and then call the chromatic population "stamp". That evidence is the same when the roles
are swapped, so coloured handwriting crossing a black or gray stamp, or crossing a printed rule,
is deleted and reported ``cleaned``. No image-only rule that separates the roles was found in
this session (see BUILD_PLAN section 19), so these regressions are strict expected failures: they
must start passing, and lose their marker, when a correction or restriction lands.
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

@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("scenario", list(ROLE_SCENARIOS))
def test_integrity_invariants(method, scenario):
    """Holds today and must keep holding: review returns the input exactly; rejected proposals
    are kept apart from actual interventions; changes only where the intervention says."""
    for m, g, s in cases(scenario):
        f = make_case(scenario, m, g, s)
        before = f.image.copy()
        est, res = clean_image(f.image, method)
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
    stamp untouched. This is the removal a blanket restriction would give up."""
    cleaned = 0
    for m, g, s in cases(scenario):
        f = make_case(scenario, m, g, s)
        _, res = clean_image(f.image, method)
        away = f.pen_mask & ~stamp_support_with_margin(f)
        assert int(((res.change_map > 0) & away).sum()) == 0, (m, g, s)
        cleaned += res.status == "cleaned"
    assert cleaned >= len(cases(scenario)) // 2


# ---------------------------------------------------------------- reproduced failure (strict xfail)

ROLE_FAILURES = ["blue_pen_black_stamp", "blue_pen_gray_stamp", "violet_pen_black_stamp",
                 "blue_pen_black_stamp_printed", "blue_pen_printed_no_stamp"]


def damaging_cases(scenario, method):
    bad = []
    for m, g, s in cases(scenario):
        f = make_case(scenario, m, g, s)
        _, res = clean_image(f.image, method)
        lost = int(((res.change_map > 0) & f.pen_mask).sum())
        if lost:
            bad.append((m, g, s, res.status, round(lost / int(f.pen_mask.sum()), 3)))
    return bad


@pytest.mark.xfail(strict=True, reason=(
    "M1c known failure: the deletion evidence (neutral ink connected to chromatic ink) is "
    "invariant under swapping ink roles; coloured handwriting over a neutral stamp or printed "
    "line is deleted and reported 'cleaned'. No defensible image-only role rule found; "
    "restriction proposed for owner approval."))
@pytest.mark.parametrize("method", list(METHODS))
@pytest.mark.parametrize("scenario", ROLE_FAILURES)
def test_coloured_handwriting_over_neutral_structure_not_deleted(method, scenario):
    assert damaging_cases(scenario, method) == []


@pytest.mark.xfail(strict=True, reason=(
    "M1c finding on an existing M1b scenario: colour jitter tints the black stamp (hue ~275-300 deg), "
    "chroma treats it as stamp colour and deletes 5-16% of black handwriting while reporting 'cleaned'."))
def test_black_on_black_chroma_does_not_delete_handwriting():
    assert damaging_cases("black_stamp_black_pen", "chroma") == []


@pytest.mark.xfail(strict=True, reason="M1c known failure: no damaging case may be reported 'cleaned'.")
@pytest.mark.parametrize("method", list(METHODS))
def test_role_reversal_never_reported_cleaned(method):
    reported = [(sc, m, g, s) for sc in ROLE_FAILURES for (m, g, s) in cases(sc)
                if clean_image(make_case(sc, m, g, s).image, method)[1].status == "cleaned"]
    assert reported == []
