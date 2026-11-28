# E006 protocol — role-aware ink segmentation on synthetic overlaps (frozen 28 November 2026)

Frozen before the first training step. Machine-readable version: `experiments/configs/E006-role-aware-segmentation.json`
(version 1.1; 1.0 → 1.1 changed only `max_steps` 18,000 → 16,000 after the smoke test, before run 1). Baseline specification: [M1C_NEXT_EXPERIMENT.md](M1C_NEXT_EXPERIMENT.md) section 4. This page resolves the
points that specification left open. Nothing here is a result.

**Status of the experiment.** Feasibility test of one idea: can a small segmenter trained only on synthetic overlaps tell
handwriting from stamp ink when colour cannot (M1c role reversal)? It is not a validated cleaner. Product remover R-M1c
(0.3.0, no automatic deletion) stays active whatever the outcome; promotion needs a later explicit owner decision. Learned
deletions are applied only through the evaluation-only path, and only as deletion to the local paper tone.

## 1. Supervision and overlap

- **Multilabel, not four exclusive classes.** Four sigmoid outputs per pixel: `pen`, `stamp`, `print` (latent layer present,
  drawn coverage ≥ 0.5) and `hidden`. Handwriting and stamp can both be 1 at the same pixel; a **true rendered overlap** is
  `pen ∧ (stamp ∨ print)`. No pixel is relabelled "stamp" because the stamp was rendered last.
- **Visible contribution is kept separately** from latent masks. Under `multiplicative` mixing all inks contribute (optical
  densities add). Under `alpha_over_scan` a later layer covers earlier ones; a latent pixel whose transmitted share is
  < 0.5 is **hidden**. The `hidden` target says "ink is here but cannot be seen": any output there is a guess.
- **Ambiguous** (never deleted) is produced by two separate routes, recorded separately in the estimator statistics:
  (a) *predicted overlap or hidden ink*: stamp-like pixel with `p_pen ≥ t_pen` within `guard_radius`, or `p_hidden ≥ t_hidden`,
  or `p_print ≥ 0.5`; (b) *prediction uncertainty*: stamp-like (`p_stamp ≥ 0.5`) but not confident (`p_stamp < t_stamp`).
  If the ambiguous share of stamp-like pixels exceeds `max_uncertain_share`, the case goes to `review`.
- **Pen alpha is estimated**, not annotated: darkness of the clean Mendeley scan relative to its paper level; values < 0.1 set
  to 0; the original pen colour is replaced by an assigned colour. Faint edges and scanner noise are label noise. During
  training the pen target uses alpha ≥ 0.25 (protective margin); metrics use the latent mask alpha ≥ 0.5 and report stroke
  edges (0.15–0.5) separately.

## 2. Data separation

- E004 manifest, splits and protocol are reused unchanged and verified by hash on every load.
- **Training:** the 204 E004 development writers (5,610 eligible signing instances), training families `round` and `oval`.
- **Validation writers (102)** are divided before any example is generated, by `sha256("E006:<writer>")`: 51 **selection**
  writers (1 instance each; checkpoint and thresholds) and 51 **diagnostic** writers (2 instances each; evaluated once after
  freezing). List and instance hashes are in the config; the loader refuses a different allocation.
- **Withheld stamp family:** `rect` (the pre-existing M1b box stamp) appears neither in training nor in selection.
- **Seeds:** training 1,000,000 + sample index; selection 2,000,000+; diagnostic 3,000,000+.
- **E004 test writers** are never loaded; `allowed_writers` raises if any would enter an E006 role.
- **Honest status:** validation writers already appeared in E004/E005 analyses (scores, not segmentation). The diagnostic half is
  separate from E006 selection, but it is not an untouched project-level test.

## 3. Scenarios and case counts (diagnostic)

14 scenarios × 2 mixtures × 102 instances = **2,856 cases**; the family per (instance, mixture) cycles through round/oval/rect, so
role-swap partners share pen placement, stamp shape and family.

| Group | Scenarios | Cases |
|---|---|---|
| different_colour | red stamp/black pen; blue stamp/black pen; same + printed | 612 |
| role_reversed | blue pen/black stamp; blue pen/gray stamp; violet pen/black stamp; blue pen/black stamp + printed | 816 |
| same_colour | blue/blue; black/black | 408 |
| similar_colour | navy pen/cyan-blue stamp | 204 |
| unstamped | black pen; blue pen | 408 |
| unstamped_printed | black pen + print; blue pen + print | 408 |

Stamped cases: 2,040 (680 per family). Selection uses the same scenarios on 51 instances, families round/oval only (1,428 cases).

## 4. Arms (identical inputs)

`learned` (frozen checkpoint and thresholds) · `chroma` and `optical-density` (frozen classical proposals, remover 0.2.0 logic,
evaluation-only) · `r_m1c` (product remover 0.3.0: no deletion) · `oracle` (true stamp-only pixels deleted — **unavailable in
real use**, an upper bound).

## 5. Metrics (per case; denominators from latent masks of that case)

Pen loss overall, in overlap and outside overlap; stroke-edge loss; printed-content loss; stamp-only removal and unflagged
stamp residue; skeleton survival (latent pen skeleton within 1 px of *surviving pen* pixels, so retained stamp/print never count
as preserved handwriting); added stroke components (a **proxy** for broken strokes); pen evidence retained and unflagged; review
rate; deletion coverage; overlap and hidden pixels inside `ambiguous_mask` (calibration proxies). Reported per group, per family,
per mixture, for role-swap pairs and per case (failures listed, not only averages).

## 6. Gates (fixed; not relaxed after results)

- **C1** role_reversed: pen loss ≤ 1 % in ≥ 95 % of cases and no case with applied deletion and pen loss > 5 %; must also hold on
  the withheld-family subset.
- **C2** different_colour: mean stamp-only removal ≥ better classical arm − 0.05, and mean pen loss ≤ that arm's.
- **C3** same_colour: every case pen loss ≤ 1 % or no deletion applied.
- **C4** deletion applied in ≥ 50 % of stamped cases.
- **C5** (descriptive) no applied deletion visibly on handwriting in any of the 20 customer development crops.

**Stop and keep R-M1c** if C1 fails; if C1 is met only by abstaining on > 80 % of different_colour cases; if synthetic success
comes with visible handwriting deletion on any crop. Budget: ≤ 2 runs × 4 h, ≤ 8 h total including smoke tests, no architecture
search.

## 7. Threshold selection (selection subset only)

Grid: `t_stamp` {0.7, 0.8, 0.9} × `t_pen` {0.1, 0.2, 0.35} × `guard_radius` {1, 2} × `max_uncertain_share` {0.35, 0.5, 0.7};
fixed `t_hidden` 0.3. Constraints: role_reversed pen loss ≤ 1 % in ≥ 97 % of cases and no applied case > 5 %; same_colour every
case ≤ 1 % or no deletion; unstamped (with/without print) mean pen loss ≤ 0.005. Objective: maximise mean different_colour
stamp-only removal; tie-break lower mean pen loss. If nothing meets the constraints, take the point with the fewest role-reversed
failures and report it.

## 8. Customer development crops (C5)

Only after checkpoint and thresholds are frozen: the same 20 crops at the audit's recorded coordinates, original hashes verified,
panels and change maps inspected visually, all outputs in ignored `data/company/`. No tuning or retraining from them; no
FAR/FRR/EER or pixel-accuracy claim (no writer labels, no clean counterparts).
