"""Occlusion-aware signature verification (osv).

M1a/M1b scope: synthetic fixtures and an evaluation matrix, two deletion-only stamp cleaners
(chroma baseline, experimental optical density), and a provenance writer.
M2a slice 1: image loading and normalisation, case manifests, reference enrolment and an
unvalidated classical comparison baseline (diagnostic only; no encoder, no verdicts).
R-M1c (remover 0.3.0): no stamp deletion is applied automatically; proposals are kept separately.
"""

__version__ = "0.1.1"
