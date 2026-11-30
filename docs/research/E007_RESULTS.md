# E007 results — signature extraction policy and letterform-interference data

30 November 2026. Research experiment; protocol frozen before training in `E007_PROTOCOL.md`. **Outcome: not an
improvement under the predeclared rule (S2 and S5 fail).** The candidate removes typeset interference far better than
every other arm, but it also deletes signature or handwriting ink on 7 of the 20 development crops. Product R-M1c is
unchanged: it never deletes, and its output equalled its input on all 20 crops.

## What was tested

| Arm | Model | Output policy |
|---|---|---|
| A | frozen E006 `best.pt` (149d28e3…cb52b5) | original E006 stamp-deletion policy, frozen thresholds |
| B | same checkpoint | extraction policy `signature_extraction_e007` 0.1.0 (keep `p_pen ≥ 0.5`, rest to paper) |
| C-ctrl | E006 `best.pt` fine-tuned 3,014 steps on the E006 recipe (sha256 5cc4ac52…c1d0) | extraction policy |
| C | E006 `best.pt` fine-tuned 3,014 steps on 50 % E006 + 50 % E007 letterform recipe (sha256 0abd4e3d…166b) | extraction policy |

C and C-ctrl differ only in the data recipe: same initialization, loss, optimizer, schedule, seed, step count and pen
source per sample index. The E007 generator adds typeset words, framed/round text stamps, logos, printed form text and
rules from Pillow's bundled Aileron font and OpenCV Hershey fonts, plus acquisition effects (blur, JPEG, halftone). No
script fonts, no customer content. Typeface `hershey_triplex` was withheld from training for a generalization stratum.

## Compute (cap 120 min, used 100.0 min)

| Run | Steps | Wall minutes | Note |
|---|---|---|---|
| benchmark | 100 | 1.6 | 0.57 s/step, MPS |
| candidate C | 3,014 of 4,200 planned | 59.2 | stopped by the 50-min cap, measured in wall clock; the Mac idle-slept three times (63 s, 152 s, 922 s) and that time is counted |
| control C-ctrl | 3,014 | 39.2 | step count fixed to the candidate's final step (matched); run under `caffeinate -i` |

Both runs stop at the same point of a cosine schedule over 4,200 steps, so the learning rate was not annealed to zero.
This change was recorded in the config before any evaluation. A short fine-tune cannot show that the architecture is
inadequate.

## Synthetic results (exact pairs, E006 validation diagnostic writers)

E007 diagnostic plan: 1,632 cases, of which 1,428 contain stamp or print interference. E006 diagnostic, every fourth
case: 714 cases.

| E007 set, all 1,632 cases | A | B | C-ctrl | C | oracle |
|---|---|---|---|---|---|
| isolated (all-cases count) | 204 | 204 | 204 | 1,004 | 1,632 |
| isolated rate on 1,428 interference cases | 0 | 0 | 0 | **0.564** | 1.0 |
| pen retained, mean / median | 0.981 / 1.0 | 0.948 / 1.0 | 0.949 / 1.0 | 0.950 / 0.979 | 1.0 |
| cases with pen retained < 0.90 | 94 | 113 | 104 | **242** | 0 |
| stamp-only residual, mean | 0.891 | 0.753 | 0.744 | **0.026** | 0 |
| print-only residual, mean | 0.913 | 0.356 | 0.287 | **0.084** | 0 |

The 204 isolated cases of A, B and C-ctrl are the unstamped cases; none of these arms isolates any case with interference.

By group for C (n, isolated, mean pen retained, cases < 0.90): same colour 408, 212, 0.947, 70; different colour 306,
192, 0.964, 25; role reversed 204, 125, 0.954, 27; printed only 204, 147, 0.976, 13; similar colour 102, 79, 0.975, 2;
acquisition 204, 51, 0.847, 102; unstamped 204, 198, 0.995, 3. The acquisition group is weak for every arm (B 0.624,
C-ctrl 0.613). The worst C cases are a gray text stamp with halftone print over black pen, with 0.31–0.45 of the pen
retained.

E006 subset (714): isolated B 0.657, C-ctrl 0.675, C 0.672; mean pen retained B 0.992, C-ctrl 0.991, C 0.978;
stamp residual B 0.212, C-ctrl 0.204, C 0.093.

Learning evidence (selection loss logging, IoU pen / stamp / print on E007 selection cases): before fine-tuning
0.36 / 0.08 / 0.03; C after 0.75 / 0.83 / 0.43; C-ctrl after, unchanged at about 0.36 / 0.09 / 0.04.

| Criterion (predeclared) | Value | Result |
|---|---|---|
| S1 C isolated ≥ B + 0.20 and ≥ C-ctrl + 0.10 | 0.564 vs 0 and 0 | pass |
| S2 C median pen retained ≥ 0.97 and share < 0.90 ≤ 0.05 | 0.971 and **0.167** | **fail** |
| S3 E006 subset: C mean pen retained ≥ B − 0.02 | 0.978 vs 0.992 | pass |
| S4 withheld typeface: C isolated ≥ B + 0.10 | 0.546 vs 0 (n = 714) | pass |

Caveats from the pre-commit review:
- S4 is weak evidence of generalization. The withheld `hershey_triplex` shares Hershey serif glyph shapes with the trained `hershey_complex`. A visually distinct withheld face is needed next time.
- Arm A counts kept ink with E006's darkness threshold, while B/C/C-ctrl count every pixel the model labels as ink. Faint pixels are therefore scored slightly differently. A is outside S1–S4 and isolates no interference case, so no conclusion changes.

## Real development crops (descriptive, private, all 20)

These are the same 20 previously audited crops: page and crop hashes verified, no new pages opened, no training or tuning
on them. The method was blind review: panels showing the four arms in a per-crop shuffled, anonymous order (fixed seed),
with verdicts recorded before the key was opened. There are no pixel labels and no percentages. After unblinding, a
pixel-level check showed that the reviewer had missed small changes by arm A on three crops and wrongly called one A
output changed. Four A verdicts were corrected and the corrections are labelled. No other arm was changed.

| Arm | I isolated | M mostly | P partial | D visible loss | E empty | U unchanged |
|---|---|---|---|---|---|---|
| A | 0 | 0 | 3 | 1 | 0 | 16 |
| B | 0 | 1 | 18 | 0 | 0 | 1 |
| C-ctrl | 0 | 1 | 18 | 0 | 0 | 1 |
| C | 1 | 4 | 8 | **7** | 0 | 0 |

Other handwriting kept (flag H): 2 crops under each arm.

**Removal:** C removes most typeset stamp text, logos and form labels that B and C-ctrl keep. This is the first arm that
isolates or nearly isolates any real crop (5 of 20).

**Preservation:** C visibly deletes ink in 7 crops:
- a faint long stroke;
- most of one signature;
- short handwriting of unresolved identity;
- a signature tail under a stamp;
- part of form-filled handwriting;
- much of a signature on a halftone crop;
- handwriting on an unstamped crop (over-correction).

B and C-ctrl delete nothing visible but remove almost no interference. On the owner-highlighted case, a black signature
over black serif lettering, every arm is partial: C still predicts the serif lettering as pen.

S5 (C ≥ 5 crops at I/M and no more D than B): 5 crops at I/M, but 7 D against B's 0. **S5 fails.**

**Assisted (separately labelled, 5 pilot crops, agent-drafted box, not owner-reviewed, judged after unblinding):**
- C with the box: I 1, P 3 (with one H), D 1.
- B with the box: P on all 5.

A box removes distant interference but cannot separate lettering connected to the strokes.

## Interpretation

- H-policy supported: without an extraction policy, print and lines are never removed (A). The policy alone does not help, because the E006 model labels typeset ink as pen (B ≈ A on interference).
- H-data supported for removal, not for safe extraction. The matched control shows that the gain comes from the letterform data, not from more steps. The same data taught the model to delete ink at the edges of the pen distribution: faint, halftone, same-colour overlap, and neat or short handwriting.
- Representation limit unchanged: keep/delete cannot restore mixed or hidden pen pixels (oracle shows the ceiling on synthetic pairs only).

## Next step (one, justified by the observed failure)

The failure is pen loss, so the next step targets preservation. Owner correction of the five draft annotations would
give a first small set of real labelled crops for measuring pen loss. A second bounded fine-tune would then penalise pen
false negatives and add bold serif typefaces and degraded/halftone pen examples, with stop condition S2 plus "no more D
than B" on the real crops. Generative restoration is not justified yet. R-M1c stays in force; nothing is promoted.
