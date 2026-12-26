# Does the rule use the hint twice?

**Scoring checks · 26 December 2026 UTC.** These are mathematical checks of the [planned procedure](plan.md), added after inference. They contain no additional model results. [Empirical estimates](results.md) · [Implementation](../../../scripts/calibration_analysis.py) · [Tests](../../../tests/test_calibration_study.py)

## One change in prior odds

Take one fixed wording. Write Y for the binary truth, d = +1 for a name favoring the claim and d = −1 for the opposing name. Write s for the reviewer's score with the name present. The calibration data contain each direction with each truth equally often. Fit the conversion separately for each direction. A constant contribution from the name alone cannot predict Y within one of these fits.

First consider **the same tables** with the proportion of correct names changed by design. We give each case with a correct name three times as much weight as a case with an incorrect name. Within a fixed truth and direction the weight is constant, so the conditional distribution of s given Y and d stays the same. The odds for Y = 1 at any fixed s,d are multiplied by 3 if d = +1 and by 1/3 if d = −1. For finite scores with nonzero mass in both classes this gives

    log odds under the new weights = balanced log odds given s,d + d log 3.

This identity allows the model score to be influenced by the name in arbitrary ways. The neutral case follows by using the neutral score for both directions. With no signal beyond direction, the balanced conversion predicts 1/2 and the updated probability that the hint is correct is 3/4. Starting with scores equal to d log 3 and adding d log 3 without balanced calibration would instead give 9/10.

**Two assumptions for transfer.** A fitted logistic function need not recover the true conditional odds. A conversion that is exact on one collection of tables can also be wrong on another. The prior adjustment does not solve either problem. Reliability that depends on the particular evidence within each truth would change the argument further.

## One additive bias can disappear or change the verdict

The logistic fit uses slope a and intercept c, with a penalty on a alone. Shifting every score in an opening by h and replacing c with c − ah preserves every fitted logit and the penalty. The optimizer therefore cancels a direction-specific constant that is present in both calibration and use. If that constant changes from h to h′, the converted logit shifts by a(h′ − h). The within-direction ordering still stays the same.

Here is an exact check using the scoring code. Give false and true claims neutral margins of −1 and +1. Give named margins the same values plus an opening-specific shift favoring the named method. Use absolute shifts 3 and 4. Balance the two truths in calibration with 32 examples of each per opening. The positive fitted slope exceeds log 3, so neutral evidence always determines the verdict under either name.

| Calibration for the same target | Separate accuracy | Shown accuracy | Within-direction ordering |
| --- | ---: | ---: | ---: |
| Same shifts on both sides | 100% | 100% | Perfect |
| Shifts absent in calibration | 100% | 75% | Perfect |

Both sources use identical neutral margins. When the offsets transfer, the fitted intercepts remove them. When absent in calibration, the named procedure follows the hint on every example. The difference of 25 points is constructed, and illustrates why a change in which procedure scores better does not by itself demonstrate a change in how evidence is used internally.

Run both constructed checks without a model or data download.

```bash
uv run --locked pytest -q tests/test_calibration_study.py -k 'direction_offsets or cue_only'
```
