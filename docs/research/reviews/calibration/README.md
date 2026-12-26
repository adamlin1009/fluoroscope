# Review of the calibration study

**26 December 2026 UTC · Post-result checks.** The [original study](../../calibration/results.md) compared two ways of using a fallible hint. When calibration data changed, the advantage of keeping the hint outside the prompt changed by **+2.31 percentage points** [−0.02, +4.51]. The estimate remains inconclusive. The point difference persists after equalizing nominal sample sizes. Its magnitude is sensitive to how strongly we shrink the logistic slopes. The data do not identify a change in internal reasoning.

## What the reviewers knew

Roundtable `bf320e71b` used the summary written and saved **before** scoring. We sent it **after** scoring. No outcomes, lead interpretation or previous reviews were included. Codex, Claude, Gemini and Neon replied independently in 486 seconds elapsed, without discussion. Claude was the preselected critic. This was a protocol critique by AI systems. No external investigator ran the code. Original request, summary, replies and timing in `artifacts/hq/reviews/20261226T0344-CalibrationProtocol/`. [Ledger](../ledger.csv) · [Follow-up plan](plan.md)

| Reviewer | Main objection | How it fared |
| --- | --- | --- |
| Codex | Bootstrap samples of easy items can perfectly separate the labels. A large slope can overwhelm the hint. | Four such fits in the measurement resamples. The study already penalized slope. A large change in that penalty attenuates the estimate. |
| Claude | Difficulty rather than provenance might be responsible. Check margin overlap and isolate gap size in training. | Substantial overall overlap, weaker overlap by truth. The isolated gap estimate went in the opposite direction and covered zero. |
| Gemini | Historical conversions may fail on paraphrases. Test original language and fit within each kind of example. | The estimated contrast was larger on original openings. Neither procedure wins within every matched stratum. Keep both wordings in the primary result. |
| Neon | Differences in size, score scale and calibration composition could distort the result. Check cells, penalty and base transfer. | Subsampling preserves the point direction. Strong standardized shrinkage attenuates it. The unadapted checkpoint has almost no pooled contrast. |

The review summary omitted the existing penalty and several preplanned stratifications. The fit used a squared-slope penalty from the start. A perfectly separated training sample therefore does not imply failure of the optimizer. See the [analytic checks](../../calibration/checks.md) for when the hint is counted once and how a changed offset can move decisions at identical rankings.

## Separation and support

No [full fit](fits/fits.csv) showed complete or quasi separation, over 25 models, five openings and two sources. Of the [refits](fits/bootstrap.csv) in the original 4,000 resamples, there were four strict separations among 319,640 on measurements, none among 319,640 on earlier synthetic families, and no quasi separation. These are counts of distinct refitted block members and openings within each draw. They are dependent.

| Adapted fits, 120 per source | Measurements | Earlier synthetic |
| --- | ---: | ---: |
| Observations per direction or neutral fit | 210 | 576 |
| Errors at the raw threshold, range | 13–36 | 136–228 |
| Errors at the best possible one-dimensional threshold, range | 10–22 | 133–190 |
| Median slope in original units | 0.722 | 0.438 |
| Median slope times source standard deviation | 5.388 | 1.364 |
| Target scores outside the source range | 0.00% | 0.48% |
| Outside the corresponding range for the same truth | 8.51% | 2.48% |

Percentages average equally over fits and openings. Overall overlap does not guarantee the same proportion of true claims at a given score. The two neutral fits let the model displace a hint on [55.33% and 37.17% of cases](../../calibration/results/utility.csv). This is consistent with a change of scale. The review suggested near-vertical logistic fits, but complete separation is too rare to require that explanation.

## Sensitivity to the conversion

The [penalty check](fits/penalty.csv) keeps the data fixed. C is the difference between calibration sources in separate minus shown accuracy. Positive values indicate a larger advantage with measurement calibration.

| Slope penalty λ | C in raw units, pp | C with standardized training scores, pp |
| ---: | ---: | ---: |
| 0.1 | +2.317 | +2.127 |
| 1 | +2.305 | +1.566 |
| 10 | +2.094 | +0.403 |

A penalty λ on the standardized slope equals λ times the source variance on the raw slope. The median variance was about 54.05 and 10.66 respectively. The final column thus changes shrinkage substantially and unequally. These alternatives are retrospective sensitivity checks. They do not change the chosen estimator or its original interval.

With [105 synthetic families and one gap each](fits/size.csv), the mean contrast in 1,000 subsamples was +2.371 pp. The middle 95% ranged from +1.632 to +3.122 pp. Only the synthetic rows varied. This quantity does not include target, block or measurement uncertainty. The unadapted Qwen checkpoint had C = −0.033 pp with the original full calibration, with opposite signs on the two wordings. There is no independent model-family replication.

## Does training on larger gaps reproduce the effect?

Using the same family folds and training sample sizes, [training on gap 9 instead of gap 1](gap/gap.csv) changed separate minus shown accuracy by **−0.255 pp** [−1.110, +0.228] on adapted Qwen and −0.130 [−0.879, +0.404] on the base. Both estimates are uncertain. The fitted procedures use both majority variants. Changing the gap also changes the numbers on the page. The [1,000 draws](gap/draws.csv) hold family copies together and refit within fold. A separate [request-ID check](../../../../tests/test_calibration_review.py) fits 2,500 regressions with a second optimizer and reproduces the paired point comparisons.

On [the eight adapted-model strata](gap/cells.csv) crossing wording, majority and gap, the historical contrast was positive in every cell, from +1.14 to +4.31 pp. That does not mean separate always wins. The original and paraphrased contrasts averaged +2.978 and +1.632 pp respectively. When conversions matched target gap, separate won on accuracy in four cells and on log loss in six. When additionally matching majority correctness, separate won on both metrics in six cells. The last diagnostic uses the answer key to identify majority correctness. It cannot be used to route real cases. Neither it nor the known arithmetic solution justifies recommending the model.

## Verify

All new checks use the stored margins and CPU only.

```bash
UV_OFFLINE=1 bash scripts/replay_calibration_review.sh
uv run --locked pytest -q tests/test_calibration_review.py tests/test_calibration_study.py
```

[Fit checks](../../../../scripts/calibration_review.py) · [Gap and cell checks](../../../../scripts/calibration_review_gap.py) · [Earlier source study](../../calibration/README.md) · [Research log](../../log.md)
