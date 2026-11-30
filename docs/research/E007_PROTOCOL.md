# E007 protocol — signature extraction policy and letterform-interference data (frozen before training)

30 November 2026. Research experiment, not a product change. Product remover R-M1c stays unchanged and is shown
separately. Owner authorization for this session: inspection of the same 20 audited customer crops, private draft
annotations, experimental training on Mendeley v1 development writers plus procedural assets (≤ 120 min total compute),
commit/push of non-sensitive code. Not authorized: training on customer images, more customer pages, new packages,
datasets or weights, external upload of customer material.

## 1. Diagnosis (Phase 1, observations separated from hypotheses)

Observations (code and the 20 frozen role maps):

1. **Pen target.** Each E006 example contains exactly one Mendeley signature as `pen`. There is no other-handwriting
   class. On crops with form-filled handwriting (two of the 20 visibly) a perfect `pen` detector still keeps it.
2. **Print and lines cannot be removed by the E006 policy.** `estimate_from_probs` guards `p_print ≥ 0.5`; only confident
   stamp pixels are deletable. The policy is stamp deletion, not signature extraction.
3. **Most real typeset ink is predicted as pen.** On all 20 crops pixels at `p_pen ≥ 0.5` far exceed stamp + print
   predictions (e.g. 6,637 / 589 / 247 px on one crop). Stamp lettering, company names, logos and form labels are blue
   (pen) in the role maps.
4. **Synthetic interference has no letterforms.** E006 stamp "text" is dashes and short polylines on rings; printed
   "text" is rectangle outlines plus one rule. Real stamps here are mostly typeset words (often bold, often borderless),
   logos, framed text, round stamps with letters, frequently black or gray, plus form labels and lines. The only curved,
   glyph-like ink in training was handwriting.
5. **Scale is not the cause.** Median stroke width (2 × distance transform on the skeleton of dark ink) is 1.9 px on
   18/20 crops and 1.9 px on all 8 synthetic clean pairs; inference runs at native resolution without resizing.
6. **Representation limit.** Any pixel-keeping/deleting output keeps the observed colour of mixed overlap pixels and
   cannot show pen hidden under opaque ink. Correct classification is not complete restoration.

Hypotheses tested here:

- **H-policy:** an explicit extraction policy (keep only predicted signature ink, everything else to paper) is necessary
  for print/lines to be removed at all. Tested by A vs B (same frozen checkpoint).
- **H-data:** adding typeset letterforms (text stamps, framed/round text stamps, logos, printed form text/lines) and
  acquisition effects to training lets the model label typeset text as non-pen on real crops. Tested by C vs C-ctrl
  (matched control: only the data recipe differs).

Not addressed (stated limits): separating the target signature from other handwriting automatically (no permitted
source of incidental handwriting; a different writer's signature is not a realistic substitute); recovering hidden
strokes; generative restoration (no assets or budget in this pilot).

## 2. Arms

| Arm | Model | Output policy |
|---|---|---|
| A | frozen E006 `best.pt` (sha256 149d28e3…cb52b5) | original E006 deletion policy, frozen thresholds from `selection.json` |
| B | same checkpoint | extraction policy `signature_extraction_e007` 0.1.0, `t_keep = 0.5`, `min_keep_pixels = 60` |
| C-ctrl | E006 `best.pt` fine-tuned on the E006 recipe | extraction policy, same parameters |
| C | E006 `best.pt` fine-tuned on 50 % E006 + 50 % E007 letterform recipe | extraction policy, same parameters |
| assisted (separate label) | B and C | extraction + keep only components touching a marked box; only on the 5 pilot crops whose draft box exists |
| oracle (synthetic only) | true pen mask | shows the representation limit; unavailable in real use |
| R-M1c product | classical | unchanged; shown separately; never deletes |

`t_keep = 0.5` is fixed a priori; no threshold is tuned for any arm. A vs B isolates the policy. C vs C-ctrl isolates the
data recipe: identical initialization (E006 `best.pt`), architecture, loss (`e006_train.loss_fn`), optimizer (AdamW,
lr 5e-4, wd 1e-4, 3 % warm-up then cosine), batch 16, torch seed, step count, same pen source per sample index, and the
same output policy. Checkpoint rule: final step, no selection. C vs B is a combined intervention (data + more steps).

## 3. Data and splits

Training: E004 development writers only (E006 allocation, hashes verified by `load_inputs`). Selection-loss logging:
E006 validation selection half (E006 and E007 selection plans, fixed strides). Diagnostic: E006 validation diagnostic
half. E004 test writers closed. E007 typeface `hershey_triplex` is withheld from training and selection; the E007
diagnostic plan uses it for odd instance indices (typeface generalization stratum). Generator `e007-0.1.0` adds
procedural typeset elements from Pillow's bundled Aileron font and OpenCV Hershey stroke fonts (no script fonts, no
system fonts, no customer content). E006 generator, records and checkpoint are not modified.

## 4. Compute

Total cap 120 minutes of optimization, including benchmark, smoke tests and restarts. One process at a time, 3 data
workers, nothing heavy alongside. Plan: benchmark ≤ 3 min; two runs with the same fixed step count chosen from the
benchmark so each fits ≤ 50 min; preview panel (synthetic selection cases only) after 15–20 min of the candidate run.
If the cap is reached, the runs stop at the cap; no silent extension. A short fine-tune cannot establish that an
architecture is inadequate; non-convergence will be reported.

## 5. Metrics (exact synthetic pairs) — predeclared

From `osv.evaluation.e007_metrics.extraction_metrics`, on latent masks of each case: pen retained (overall, in overlap,
outside overlap), pen skeleton survival, stamp-only / print-only residual (separately), kept foreign pixels, mixed kept
pixels, pen hidden pixels (unrecoverable), empty / no signature found.

**Isolated** (per case): extracted, non-empty, pen retained ≥ 0.95, skeleton survival ≥ 0.95, and stamp-only, print-only
and stamp∩print residual each ≤ 0.05 where present. An unchanged image fails (residual 1). An empty image fails. A
broken signature fails (retention/skeleton).

Evaluated sets: E006 diagnostic plan, every 4th case (old interference) and the full E007 diagnostic plan (letterform
interference), all arms; reported by group and by typeface stratum with sample counts; worst five cases by pen retained.

## 6. Pilot success criteria (fixed now)

Synthetic (E007 diagnostic, stamped or printed cases):
- S1 C isolated rate ≥ B + 0.20 and ≥ C-ctrl + 0.10.
- S2 C median pen retained ≥ 0.97 and share of cases with pen retained < 0.90 ≤ 0.05.
- S3 no regression on the E006 diagnostic subset: C mean pen retained ≥ B − 0.02.
- S4 on the withheld typeface stratum, C isolated rate ≥ B + 0.10.

Customer crops (descriptive, all 20, development material, no pixel ground truth):
- Panels for arms A, B, C-ctrl, C are rendered with a per-crop shuffled, anonymous arm order; verdicts are recorded
  before unblinding. Verdicts: **I** isolated (target signature present, no visible interference beyond specks, no
  visible stroke loss); **M** mostly isolated (small interference fragments, signature intact); **P** partial
  (substantial interference remains, signature intact); **D** visible signature/handwriting loss; **E** empty;
  **U** unchanged/refused. Flag **H** when other handwriting is kept (then not I).
- S5 "materially better on real crops": C has ≥ 5 crops at I or M, and at most as many D crops as B.
- No customer pixel percentages. Drafted annotations are not used for metrics or training.

Outcome rule: E007 counts as an improvement only if S1–S5 all hold. Any other pattern is reported as it is. Thresholds,
checkpoints and case selection are frozen before customer crops are evaluated; any later iteration is a new experiment.
