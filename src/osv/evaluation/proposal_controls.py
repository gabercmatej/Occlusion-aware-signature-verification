"""EVALUATION ONLY: apply estimator deletion proposals to measure what they would do.

Product remover 0.3.0 (R-M1c) never applies a deletion. Research still needs the classical
estimators as reproducible controls (how much stamp a proposal removes, how much handwriting it
destroys), so this module applies proposals with the unrestricted remover 0.2.0 logic.

Rules:

* Use only on fictional/synthetic images or in evaluation runners whose outputs are labelled as
  not being product results. Product commands (``clean``, ``compare-case``), enrolment and
  :func:`osv.verification.compare.prepare_query` never import this module (a test enforces it).
* It adds no option to any product function; there is no flag that turns product deletion back on.
* Every result is labelled ``evaluation_only_proposal_applied`` in its metrics.
"""

from __future__ import annotations

import numpy as np

from osv.cleaning import METHODS
from osv.preprocessing.stamp_removal import PROPOSAL_REMOVER_VERSION, CleaningResult, _evaluate_proposal
from osv.segmentation.stamp_estimate import StampEstimate

LABEL = "evaluation_only_proposal_applied"
VERSION = PROPOSAL_REMOVER_VERSION


def apply_proposal_for_evaluation(image_rgb: np.ndarray, estimate: StampEstimate) -> CleaningResult:
    """Remover 0.2.0 behaviour: apply the proposal if it passes the remover's own checks."""
    res = _evaluate_proposal(image_rgb, estimate)
    res.metrics[LABEL] = True
    res.metrics["proposal_remover_version"] = VERSION
    return res


def clean_image_for_evaluation(image_rgb: np.ndarray, method: str, stamp_region=None) -> tuple[StampEstimate, CleaningResult]:
    if method not in METHODS:
        raise ValueError(f"unknown cleaning method {method!r}; expected one of {tuple(METHODS)}")
    estimate = METHODS[method](image_rgb, stamp_region=stamp_region)
    return estimate, apply_proposal_for_evaluation(image_rgb, estimate)
