# DV1c independent scalar recount

I enumerated the [planned comparisons](../switch_plan.md) in the [closed release](../../review_or_resample/README.md) using only the archive adapter for record access and coding. This check covers the point estimates. It does not reproduce bootstrap intervals.

## What the counts mean

Each bank contains six draft slots for one writer on one question. Of 15,294 banks, 2,362 across 2,189 questions allowed the switch. Those include 163 banks with at least one invalid writer slot. They supplied 38,055 of the 58,438 valid split triples. Giving each task and writer equal mass before conditioning, valid splits accounted for 18.151951% of all starts and eligible splits for 11.602489%. The latter represent **63.918687% of split probability**.

With `a` wrong and `b` correct writer slots, a bank supplies `6ab(a−1)(b−1)` paired assignments. I counted all ordered reader roles and fixed one wrong and one correct slot for the two other readers. I then compared each remaining wrong slot to each remaining correct slot for the focal reader. Each paired assignment retained its mass even if a reader failed. The per-bank denominators for weighting are the 20 possible writer triples, including those that could not issue. The 380,520 pairs are bookkeeping units on shared questions.

| Natural response | Raw count | Split-weighted percent of pairs |
|---|---:|---:|
| Panel followed the switch | 100,180 | 27.251793 |
| Panel opposed it | 8,216 | 2.209352 |
| Exactly one panel issued | 6,472 | 1.616353 |
| Both panels deferred | 6,844 | 1.702068 |
| Focal reader followed | 183,540 | 49.529382 |
| Focal reader opposed | 14,084 | 3.657833 |
| Both other readers issued and disagreed | 198,218 | 53.166293 |

Signed movement was **+25.042441 percentage points for the panel** and +45.871549 for the focal reader. At every assignment the signed panel switch equaled the signed focal switch multiplied by the indicator that both other votes issued and disagreed. All 81 possible quadruples of reader responses, including deferrals, passed this identity and its reference-flip check. I also independently enumerated ordered split triples. In each bank the outcome frequencies on either side matched those in the corresponding writer-majority stratum exactly, by integer cross multiplication.

## Correct decisions and the role of deferrals

All cells below are percentages per opportunity. C is the blind panel and D is the assigned panel. The C decision is identical on both sides of a pair.

| Panel and writer majority | Correct | Wrong | Deferred | D−C correct, points |
|---|---:|---:|---:|---:|
| C, either | 62.691869 | 31.023625 | 6.284506 | |
| D, right | 74.667728 | 22.782465 | 2.549806 | +11.975859 |
| D, wrong | 49.389823 | 48.139494 | 2.470682 | −13.302045 |

The difference between the D−C contrasts was +25.277905 points. It exceeds the signed reversal by 0.235464 points. The right-majority side alone issued a correct decision in 2,418 pairs (0.635044% weighted) versus 1,624 (0.399580%) on the wrong-majority side alone. Balancing the two directions gave −0.663093 points for D−C. Equal weighting of eligible banks within the original task and writer mix gave +25.182789 signed points and −0.824342 balanced points. Forced recovery gave +25.539757 signed points and −3.186912 balanced points with split weights.

## Same-verdict comparison

Exactly 732 banks had three slots on each side. Each fixed assignment of the other readers left four cross-side comparisons and four ordered same-side comparisons, two per side. This yielded 158,112 pairs of each type.

| Event | Opposite verdicts, % | Same verdict, % | Difference, points |
|---|---:|---:|---:|
| Two issued opposite decisions | 28.442096 | 8.102070 | +20.340026 |
| Any category change, including deferrals | 30.013750 | 9.488858 | +20.524892 |

Changing the assigned draft changes both its recommendation and the evidence or reasoning it offers. Opposite-verdict drafts can differ more in content or plausibility than same-verdict drafts. Each cell supplies one recorded response, so repeated-call variation remains possible. The paired contrast holds the question and two responses fixed but cannot separate those mechanisms. It also cannot identify the effect of hiding a draft. The eligible cases deliberately select writers whose verdict varies on the same question.

## Reproduction

Run [the scalar script](switch_recount.py) from the project root with access to the original scored release. It prints aggregate counts and probabilities only.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
artifacts/reviewer/expansion/venv/bin/python -m studies.draft_visibility.reviews.switch_recount
```
