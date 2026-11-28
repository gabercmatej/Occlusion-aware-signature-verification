# E006 results — role-aware ink segmentation on synthetic overlaps

28 November 2026. Protocol and configuration were frozen before training (`E006_PROTOCOL.md`,
`experiments/configs/E006-role-aware-segmentation.json` v1.1). Gates were not changed after results.
Outcome: **not ready**. Product remover R-M1c (no automatic deletion) stays in force.

## What was trained

- Small U-Net (channels 16-32-64-128-192, 1,577,828 parameters), trained from scratch, no pretrained weights.
  Four independent sigmoid outputs: pen, stamp and printed content (latent presence), plus hidden ink.
- Data: synthetic overlaps built from 204 Mendeley v1 development writers (5,610 signature instances), with procedural
  round and oval stamps and printed text or rules. The rect stamp family was withheld from training and from threshold selection.
- Compute: PyTorch 2.15.0 on Apple MPS (macOS arm64, 16 GB), about 0.7 s per step at batch 16, about 4.5–5.6 GB driver allocation.
  One run stopped at the 200-minute cap after 13,398 of 16,000 scheduled steps. The best selection loss was 0.0273 at step 13,000.
  Total training compute was about 214 of the 480 approved minutes: a 1.9-minute smoke test, an 11.2-minute aborted attempt
  (its data-loader workers were killed by an operator error and it left no checkpoint), and the 200.6-minute run.
  No second run was made: no named failure called for one, and architecture search was out of scope.
- Selection IoU at the best step was pen 0.906, stamp 0.947, print 0.959 and hidden 0.519.

## Threshold selection (51 selection writers, 1,428 cases, round and oval only)

None of the 54 grid points met the predeclared constraints. The predeclared fallback was used, which keeps the point with the
fewest role-reversed cases above 1 % pen loss: t_stamp 0.7, t_pen 0.1, guard radius 2 and max uncertain share 0.5.
That point gave 95.1 % of role-reversed cases at or below 1 % pen loss (the constraint is 97 %) and 9 same-colour failures.

## Diagnostic evaluation (51 diagnostic writers, 2,856 cases, all families)

| Gate | Criterion | Result | Pass |
|---|---|---|---|
| C1 | role-reversed: ≥ 95 % of cases with pen loss ≤ 1 %, and no applied case > 5 % | 764/816 = 93.6 %; 6 applied cases > 5 % | no |
| C1, rect (withheld) | same, withheld family | 258/272 = 94.9 %; 3 applied cases > 5 % | no |
| C2 | different-colour removal within 0.05 of the better classical arm, with no more pen loss | removal 0.639 against OD 0.902; pen loss 0.00088 against 0.00069 | no |
| C3 | same-colour: no applied case with > 1 % pen loss | 27 of 408 | no |
| C4 | deletion applied in ≥ 50 % of stamped cases | 1,775/2,040 = 87.0 % | yes |
| C5 | no visible handwriting deletion on the 20 development crops | visible deletion on 1 crop | no |

Stop condition hit: C1 fails. Abstention on different-colour cases was 13.4 %, so C1 was not being met by abstaining.

### Removal, damage and abstention by arm

The chroma and OD cleaners are classical proposals applied in evaluation only. The oracle uses ground-truth masks and is not available in real use.

| Group (cases) | Arm | Deletion applied | Mean pen loss | Cases > 1 % | Mean stamp-only removed |
|---|---|---|---|---|---|
| role-reversed (816) | learned | 86.6 % | 0.0023 | 52 | 0.64 |
| | chroma | 99.9 % | 0.748 | 810 | 0.00 |
| | optical density | 98.5 % | 0.800 | 804 | 0.00 |
| | R-M1c (product) | 0 % | 0 | 0 | 0 |
| | oracle | 100 % | 0 | 0 | 1.00 |
| different-colour (612) | learned | 86.6 % | 0.0009 | 12 | 0.64 |
| | chroma | 95.9 % | 0.0020 | 33 | 0.82 |
| | optical density | 98.7 % | 0.0007 | 9 | 0.90 |
| same-colour (408) | learned | 86.5 % | 0.0025 | 27 | 0.64 |
| | optical density | 0 % | 0 | 0 | 0 |
| unstamped, with printed content (408) | learned | 0 % | 0 | 0 | — |
| | chroma | 54.7 % | 0.362 | 208 | — |
| | optical density | 47.8 % | 0.412 | 195 | — |

By stamp family, the learned arm removed 0.88–0.89 of stamp-only ink on the trained families (round, oval), but only 0.16
on the withheld rect family, where it went to review in 37 % of cases. Removal did not generalise to the unseen stamp shape;
the model abstained there instead of damaging handwriting. Pen loss was concentrated in true overlap pixels
(role-reversed: 0.0092 in overlap against 0.0014 outside it). About 22 % of stamp-only ink was left unflagged in every stamped group.

## Real development crops (descriptive, private)

The same 20 audited crops were rerun at their recorded coordinates after the model and thresholds were frozen. Hashes were verified,
no new pages were opened, nothing was tuned and no score was computed. All 40 product runs (2 cleaners × 20) returned the input
unchanged. Through the evaluation path, the learned estimator applied deletion on 4 crops and abstained on the other 16
(9 review, 7 no stamp detected). On one crop it visibly deleted handwriting: about 30 % of a short handwritten name, which it
predicted as stamp. On all 4 crops it deleted black printed or stamped text, including form labels and a typed name. Coloured stamps on real scans were mostly predicted as pen,
so abstention there was safe by accident, not by design. The synthetic print and stamp appearance does not transfer to these scans.

## Conclusion and next step

The learned segmenter greatly reduces role-reversal damage compared with the colour-based proposals, but it misses every
safety gate except coverage. It removes less stamp ink than optical density, and on a real crop it deletes handwriting and
printed text. R-M1c stays in force. E006 is not promoted.

If this line is pursued, the recommended next step is to collect a small set of real crops with pixel-level role labels
(pen, stamp, print), under owner permission, so that the real-scan failure can be measured. This should happen before any
further synthetic training.
