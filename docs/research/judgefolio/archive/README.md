# Recount before the external comparison

**Exploratory, 26 December 2026 UTC.** I reproduced all eight rounded point estimates in the investigator's independent analysis. A positive sign at 100 labels on these two archives does not establish a threshold.

| Audit of disagreements | RewardBench 2, ridge − H (pp) | Stanford preferences, ridge − H (pp) |
| --- | ---: | ---: |
| 25 | −1.167 | −1.120 |
| 50 | −0.354 | −0.265 |
| 100 | +0.049 | +0.296 |
| All disputed | +0.267 | +0.861 |
| 100, joint 2.5th to 97.5th percentiles here | −0.410 to +0.126 | −0.781 to +0.666 |
| Same percentiles supplied by investigator | −0.410 to +0.128 | −0.814 to +0.652 |

[RewardBench 2 summary](rb2-summary.csv) · [Stanford summary](shp-summary.csv) · [Raw resample estimates](rb2-draws.csv) and [Stanford draws](shp-draws.csv)

## What was checked

The [standalone recount](../../../../scripts/judgefolio_archive_check.py) reads the [rankings](../../monotone/votes) and [preferences](../../local-information/votes), without importing the earlier fitting or scoring routines. It sets each vote to +1 if correct and −1 otherwise. Multiplying both sides of every training equation by the reference sign leaves squared error unchanged. It solves the five-variable system with unit penalty and no intercept on audited disagreements. Each of 32 possible final ballots is scored directly. A margin within $10^{-8}$ of zero falls back to majority. Unanimity stands. A tied Stanford answer is a fair independent coin, integrated over all completions. A RewardBench 2 question contributes the mean of its three preferred-versus-other comparisons.

H is the best assessment accuracy within **each** five-seat roster, then averaged over rosters. The members overlap. The 462 and 89 rosters are not independent studies. The exact original nested permutations and roster order reproduce the [2,204 published ridge estimates](../../judge-ties/results/team_sums.csv) to within $2\times10^{-11}$ pp. The all-disagreement fits on every one of the 1,000 joint resamples match the archived [first](../../judge-ties/sensitivity/rb2/draws.csv) and [second](../../judge-ties/sensitivity/shp/draws.csv) ledgers to within $10^{-12}$ pp.

We kept the earlier joint streams (97801 and 97802), 500 resamples per archive, with 32 and 128 random audits per roster per resample, now at 100 disagreements. A repeated pilot case supplies a new sampling slot. Assessment draws preserve whole prompt groups across rosters and recompute H. The supplied analysis did not specify its audit stream. **The endpoints do not match exactly.** Both pairs of supplied endpoints fall inside the simulation-noise bands in the summaries. For 500 draws, binomial order-statistic limits at 95% use one-indexed ranks 6 and 21 for the lower quantile and 480 and 495 for the upper. This is a check on Monte Carlo resolution, not proof of identical estimators or a confidence interval for deployment.

Neither archive tests transfer to the 30-judge setting. The new study audits high-entropy cases, includes a different model for votes, and compares against a much wider roster. An archive crossover was not used to pick a new primary budget.

```sh
for src in rb2 shp; do
  uv run --locked python scripts/judgefolio_archive_check.py "$src" artifacts/reviewer/judgefolio/archive
done
```
