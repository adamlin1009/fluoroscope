# What a hint reversal can tell an auditor

**Exploratory analysis of saved Qwen3-8B scores, 26 December 2026 UTC.** A reviewer can see a fallible recommendation. Can we estimate whether its corrections help by observing what it says with either recommendation? On a constructed independent error channel the answer is exact by algebra. On a simple advice rule with **the same 75% accuracy**, the estimate for our chosen procedure overstated the damage by 2.91 points. A plausible answer and a correct sign can hide a failed assumption.

[Interactive audit](figures/explorer.html) · [Design](plan.md) · [Plot PDF](figures/override_audit.pdf) · [Calculations](results) · [Development log](../log.md#2026-12-26--override-audit-on-saved-decisions)

Download the HTML and open it locally. The controls change the advice source, calibration, review procedure and assumptions. The validation toggle reveals the answer calculated from known labels. The file is self-contained.

![Audit estimates versus actual accuracy changes under the largest-column rule, followed by the change in bounds when conditional accuracy is allowed to vary.](figures/override_audit.png)

## Two observations and one assumption

We reuse the [240 families](../calibration/results.md) and all 24 adapted models. The two separate rules use a neutral model score and add the hint's log odds afterwards. The two shown rules expose the model to the name first. Reversal requires an extra model judgment only in the latter case. The conversions came from published measurements or previous synthetic tables. We keep the original 75% decision thresholds, even when the actual adviser is weaker.

- *d* is the fraction of verdicts that disagree with the hint as received.
- *c* is the fraction that disagree with the **opposite** hint when it is supplied instead.
- *q* is the adviser's known accuracy. To identify the gain we assume that accuracy remains *q* within each truth value and each pair of potential verdicts. We need this assumption for the aggregate estimator. We never ask the reviewer to report its reasoning.

Let *a* indicate that the reviewer would overrule a correct hint and *b* that it would overrule a wrong one. Under the assumption, *d* = q E[a] + (1−q) E[b] and *c* = (1−q) E[a] + q E[b]. Subtracting harm from recoveries gives

    estimated gain = [2q(1−q)(d+c) − d] / (2q−1).

This requires q > ½. At 75%, it is 0.75c − 1.25d. A reviewer that always follows has d = c = 0. One that always opposes has d = c = 1 and loses 50 points. The [estimator](../../../scripts/override_audit.py) accepts only an overall accuracy and eight joint masses. The gain compares the accuracy of review with following the advice directly.

## Does an equally reliable source give accurate estimates?

Under the two independent error policies, all gains matched the formula. These are algebraic checks on the implementation. The alternative adviser picks the winner of the run with the largest absolute difference. It is wrong on precisely one of four displays in every family. Its overall accuracy is also 75%.

| [Largest-column advice](results/errors.csv) | Actual gain, pp | Estimated gain, pp | Estimate minus actual [95% interval] |
| --- | ---: | ---: | ---: |
| Measurements, separate | −7.28 | −10.68 | −3.39 [−5.10, −1.78] |
| Measurements, shown | −9.31 | −13.74 | −4.43 [−5.84, −3.11] |
| **Synthetic, separate** | **−4.03** | **−6.95** | **−2.91 [−4.30, −1.50]** |
| Synthetic, shown | −4.20 | −7.10 | −2.89 [−4.00, −1.79] |

We chose the synthetic separate procedure because it had the best previously observed transferred accuracy. Its bias was negative as predicted. **No sign reversal occurred** in the four comparisons. The [intervals](results/intervals.csv) resample training blocks and target families in 4,000 paired draws, conditional on the fitted rules. The effects are dependent and the data have been used before.

**An obvious failure.** The neutral answer of the unadapted Qwen model gave a hint with 56.61% accuracy. Despite knowing that exact rate, applying the formula implied [154% to 227% accuracy](results/estimates.csv) across the four procedures. The observed advice and verdicts themselves rule out the assumption. In the synthetic separate condition the reviewer overruled only 1.51% of these hints. It could not possibly gain the estimated 126.59 points. The true change was +0.39. An independent hint with the identical weak reliability recovered its own true gain of +3.63 points. The small denominator magnifies violations near chance. This is one empirical distribution with related model weights. The models did not converse.

## What else could the observed decisions mean?

For each potential response type *t* (always NO, follow the hint, oppose it, always YES) and actual hint *h*, write *p* for the [observed joint mass](results/observed.csv) and *x* for the unknown subset with correct advice. Every assignment between zero and *p* with total *x* equal to *q* is a possible allocation of truth under these aggregate observations alone. On a disagreement, the mass contributing to the gain is *p* − 2*x*. Summing gives sharp limits

    d − 2 min(d,q) ≤ gain ≤ 2 min(d,1−q) − d.

For finer limits impose truth balance if known. Also allow reliability *q* ± δ in each type and truth group. The mass with type *t* and truth *h* is x(t,h) + p(t,1−h) − x(t,1−h). Multiply that total by the allowed lower and upper reliabilities to constrain x(t,h). The two linear programs minimize and maximize the gain. Each [endpoint allocation](results/witnesses.csv) is checked against the observations and the solver's dual bound. At δ = 0 a separate inversion checks whether the observed hint rates within types are possible.

| [Synthetic separate, largest column, equal truth shares](results/bounds.csv) | Compatible gain in points |
| --- | ---: |
| Constant conditional accuracy | −6.95 |
| At most 5 points of variation from 75% | [−10.53, −2.62] |
| At most 10 points | [−13.36, +2.45] |
| At most 25 points or unrestricted | [−17.41, +17.41] |

The ten-point row permits opposite signs with identical public summaries. Per 100 decisions, one compatible population corrects 2.03 wrong hints and overrides 15.39 correct ones. Another corrects 9.93 and loses 7.48. These are constructed witnesses. In the [known answers](results/validation.csv), the largest conditional deviation was [11.30 points](results/dependence.csv). The ten-point restriction therefore fails for the actual population even though the gain is in its interval. The restriction is about groups, not just the gain. The bounds are conditional on the summary provided. Retaining more features or solving the tables would change the problem. They are not confidence intervals.

## When labels are available

For binary choices only overrides can change correctness. On a random disagreement, let *s* denote the probability the reviewer was right. The gain is *d*(2*s*−1). Under the selected stress condition, 38.42% of overrides helped. With a fixed-size, equal-tail 5% binomial test the [chance of detecting the true direction](results/labels.csv) would be 59.1% at 100 labeled disagreements and 89.5% at 200. At a 17.41% disagreement rate, collecting 200 would take about 1,149 incoming decisions in expectation. This is planning for independent draws with replacement from the empirical mixture. It is not an observed success rate, a sequential rule or permission to count repeated cases as independent.

## Reproduce

After `uv sync --locked`, regenerate all nine tables, replay the unlabeled estimator, and render the figure and interactive viewer with

```bash
UV_OFFLINE=1 bash scripts/replay_override_audit.sh
```

To run the estimator alone, the following needs only the [one input](results/observed.csv), [Python script](../../../scripts/override_audit.py), NumPy and SciPy. It creates a fresh output directory.

```bash
uv run --locked python -I scripts/override_audit.py docs/research/override-audit/results/observed.csv "$(mktemp -d)/outputs"
```

The eight numeric columns after q are joint frequencies summing to one, ordered by response type then hint. The column suffix denotes the actual hint. The script emits estimates, feasible ranges and possible correct-hint masses. A zero in `compatible` rejects constant conditional accuracy. A one means the public counts allow it. Consult bounds under less restrictive assumptions. These are calculations for exact population proportions. With a random sample, uncertainty in those proportions and in q requires separate treatment.

The [full replay](../../../scripts/replay_override_audit.py) checks the raw response archive and the former utility calculation. The [request-level implementation](../../../scripts/override_recount.py) reconstructs the eight masses by parsing prompts and counting literal votes. The [alternative assumptions](results/dependence.csv) were checked after the initial results. The study was designed and executed by Codex. The [literature review](../literature.md#auditing-a-reviewer-that-can-see-its-evaluators-label) explains why noisy-label correction, counting successful revisions and paying only for disagreements are established ideas. This experiment by itself cannot establish how often the error occurs in practice.
