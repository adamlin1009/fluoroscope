# Does predicting the benefit of review beat predicting writer error?

## Decision fixed before prospective scoring

Give three independent readers **10% of valid three-draft cases**. Rank cases either by predicted improvement in correct decisions (`value`) or by predicted probability of a writer-majority mistake (`risk`). The two frozen regressions use identical inputs and the same development cases. [Fitting and transfer restrictions](development.md) · [Decision theory](theory.md) · [Acquisition plan](../review_or_resample/reference/RUNBOOK.md)

**One primary contrast.** For OLMo, compute value minus risk in correct decisions per original input separately on SEM-TAB-FACTS, SciTail and RuleTaker. Average those three effects with equal weights. A two-sided 95% paired percentile interval strictly above zero supports the predicted direction on this suite. A range below zero supports the opposite direction. A range containing zero leaves direction uncertain. Treat endpoints within $10^{-10}$ on the proportion scale as zero. Withhold this comparison if any of the three tasks is absent. This test asks about transfer to a different writer **and** different tasks. It cannot separate the two shifts.

All other intervals are pointwise, exploratory results. Show both signs and losses, including against doing nothing and cheaper policies. A win over risk can occur while both policies lose correct decisions. Require separate evidence before recommending deployment. Preserve the primary, denominator and method even if a different score, budget, policy or subgroup looks better. The companion [review versus resampling study](../review_or_resample/log.md) has a different intervention, starting rule and primary.

## What a decision buys

Within each task and writer use only the first three fixed slots. All three chains run, including retries. If any required verdict is missing, defer with no review. No alternate draft can restore eligibility. With a valid triple, the default decision is its majority. When reviewing, each of Llama, Gemma and Mistral receives one distinct draft in isolation with the source. Each of the six assignments has probability $1/6$. A missing reader verdict defers the **whole assignment** even if the available votes agree. Average the resulting correct, incorrect and deferred indicators over all assignments. A wrong decision and a deferral both contribute zero to correct yield. They remain separate outcomes.

For item $i$, let $W_i$ and $R_i$ be the three outcome masses under writer majority and review. An invalid start has $W_i=R_i=(0,0,1)$. Let $p_i$ be the review probability, zero on invalid cases. With $N$ original inputs,

$$
M(p)=N^{-1}\sum_i [(1-p_i)W_i+p_iR_i],\qquad
\Delta_i=R_{i,C}-W_{i,C},\qquad
M_C(p)-M_C(0)=N^{-1}\sum_i p_i\Delta_i.
$$

Coverage is correct plus incorrect mass. Conditional accuracy divides aggregate correct mass by coverage. Report the three outcomes per 1,000 inputs, gain per review, corrections per review and net additional correct decisions per 1,000 extra executed calls. Keep signed gains even when negative. A zero denominator is undefined.

**Eligibility and leakage.** Only the rendered task, three delivered texts and their votes enter the frozen learner. Its [runtime](predictor/runtime.py) rounds predictions to 12 decimals. The estimator consumes them as supplied. Confidence separately uses the mean across the first three drafts of mean sampled log probability per non-stop output token. No reader signal, extra writer slot, realized intervention cost, reference, development fold, sibling world, group or source rank informs a deployable score. Corpus and writer identify comparison cells. Compute predictions before opening evaluation keys. Check whole-roster completeness, frozen prediction integrity and event provenance outside the estimator. A file with an entire group missing cannot reveal that omission internally.

### Equal review volume

Within each task and writer, use rates 1, 5, 10, 20, 50 and 100 percent of valid triples. With $n$ valid inputs, rate $q$ in fractions and descending score, give a case with $H$ cases strictly above it and $T$ cases tied including itself probability

$$
p_i=\min(1,\max(0,(qn-H)/T)).
$$

Thus the expected review count is exactly $qn$, even when nonintegral. No arbitrary ID tie breaker. An implementable batch lottery randomly rounds the remaining count and samples uniformly in the boundary block. A complete batch is needed for these quotas. Random review uses $p_i=q$ on valid triples. If no triple is valid every policy starting with three drafts defers.

- `disagreement` ranks splits first, resolving both score blocks uniformly. Separately, the unrestricted split trigger reviews **every** valid split and no unanimous case. Its matched random comparator uses the observed split count divided by the valid count, zero when empty.
- `confidence` ranks low scores first. Missing values tie at the valid observed median within that task and writer. If the middle scores differ, the missing block lies between them. If no confidence was recorded, all eligible scores tie. Report the missing count. Rank lexical and latent semantic distance high first.
- The secondary [frozen fits](development.md) include transition-based expected gain, correction alone, rescue-only and signed rescue heads, adjusted signed rescue, boosted scores and matched ablations. Compare raw value with raw risk at the value penalty to check sensitivity to clipping and separate penalty choices. The weighted heads and unbounded checks are ranking scores. Do not interpret them as calibrated probabilities.
- `never` and `always` bypass feature extraction and keep the eligibility rule. Also examine the direct value rule restricted to strictly positive predictions both unrestricted and with a 10% ceiling. The exact-quota primary includes negative predictions when necessary.
- `oracle` sorts by recorded $\Delta_i$ in exact sixths. `oracle_positive` takes all strictly beneficial reviews. Both require the references and reader outcomes. They bound performance on these cases and cannot be deployed.

### Other interventions and format controls

Hold the routing probabilities fixed and substitute the following actions. For these controls the field `reviewed` is the mass sent to the action, even when early stopping buys no extra vote. Show the same actions on all valid starts and on disagreements without predictor overhead.

| Action | Decision after sending |
|---|---|
| `blind` and `solo` | Use three unaided readers by majority or one unaided Phi-4 verdict. Their autonomous versions skip the writer entirely. Also show each unaided base reader, a uniform first-three writer slot and writer majority alone. |
| `shared` | All readers see one uniformly selected slot. Three writer calls have already been incurred for eligibility and routing. |
| `sample6` | Buy all three unused writer draws in parallel. Vote across six with a fair valid tie. |
| `sample5` | Buy a uniform pair of the three unused draws in parallel. Vote across five. |
| `stop5` | Stop at three matching votes. A split needs one unused draw and possibly another, sequentially in random order. Defer on the first required failure. Unanimity stops immediately. |
| `adasc` | Use the [Adaptive-Consistency Beta rule, sections 3 and 4](https://aclanthology.org/2023.emnlp-main.761.pdf#page=4) with the study's six-slot cap, binary votes and fixed slot order. After the parallel initial triple take successive slots until the Beta tail exceeds 0.95, a required draw fails, or the bank ends. A valid tie at the cap receives half credit. |

For counts $a\ge b$ of the two verdicts, the Beta tail above one half with parameters $(a+1,b+1)$ equals $\sum_{j=0}^a {a+b+1\choose j}/2^{a+b+1}$. Even three identical votes yield only 0.9375, so launching the first three together cannot miss an earlier stop. Four identical votes suffice. This capped adaptation does not reproduce the larger sample limits in the paper. On complete banks `stop5` and `sample5` agree in expectation. For a fixed starting split and a final 3–3 tie, the five-vote majority can favor the original majority with probability $2/3$. The equality with `sample6` after averaging starting triples in the companion study need not hold here.

**Format and panel transfer.** Reuse identical routing on the constrained recovery of exhausted reader failures. Preserve every original valid verdict, elapsed work and writer failure. Include the blind and solo recovery controls. On the fourth-reader subset, recalculate the 10% cutoff on the same selected groups for the original panel and each replacement of one base reader by Phi. Report each contrast and change from the original panel under the same format, both before and after recovery. A second sensitivity refits on complete first-three natural grids only. This subset uses future information and is descriptive. Separately give the sharp binary-fill limits for the 10% value-minus-risk contrast on the recorded valid starts. Within each input the same missing reader cell must be filled consistently across policies and assignments. Majority correctness increases monotonically in vote correctness. Setting all missing votes wrong or all correct attains both extremes, reversing the choice for a negative routing difference.

## Why targeting succeeds or fails

All transition fields in a curve divide by **all inputs** in that cell. Multiplication by $N$ gives the expected count. `detected` counts writer mistakes sent for review. `corrected` counts those that become correct. `spoiled` is a correct writer decision turned wrong. `lost` counts correct decisions lost to deferral. `error_deferred` counts wrong decisions turned into deferrals. The `unanimous_` fields count only unanimous starts with the same full denominator. Distinguish the rate of errors among unanimous inputs from their share of all errors.

At the primary 10% budget let $h_i=p_{i,\mathrm{value}}-p_{i,\mathrm{risk}}$. A gain can be reconstructed in either of two ways. Compare targeted corrections minus spoils minus lost correct decisions. Equivalently compare targeted writer errors minus targeted panel wrong and deferred mass. These are signed differences of identically normalized totals. Show the contribution from capturing more errors at fixed average repair and loss rates and the residual within writer outcomes, as derived in [theory](theory.md).

Measure maximal overlap $\sum_i\min(p_{i,\mathrm{value}},p_{i,\mathrm{risk}})$ under a common uniform lottery and also independent overlap $\sum_i p_{i,\mathrm{value}}p_{i,\mathrm{risk}}$. Record fractional items, differing probabilities, nonzero input contributions, groups with any contribution and groups with nonzero summed contribution. A group can have both signs across worlds.

For each stratum $s$ of valid unanimous or split triples, let $\mu_s$ denote its average $\Delta_i$. The full-input difference partitions into allocation and within-stratum targeting,

$$
N^{-1}\sum_s \mu_s\sum_{i\in s}h_i
\quad+\quad
N^{-1}\sum_s\sum_{i\in s}h_i(\Delta_i-\mu_s).
$$

Empty strata contribute zero. Also recalculate a separate 10% quota **inside each stratum**. Show both the original allocation and the restricted results, including errors reached, rescues, spoils, losses and net gains. This separates targeting among unanimous cases from shifting calls between strata.

**Calibration.** On valid cases compare predicted and observed means, signed bias, squared error against the exact assignment mean, and expected squared loss for a random assignment. For an event or signed net change with mean $z$, the second moment equals $|z|$ because a fixed writer decision allows changes of only one sign. For score $s$ the latter loss is $s^2-2sz+|z|$. Report risk AUROC with half credit for ties when both classes occur. Reliability tables use ten equal-width bins on the prediction domain, lower inclusive and the last upper inclusive. Report nonempty bin index from zero, count, prediction mean and outcome mean. ECE weights absolute gaps by bin frequency. For principal direct and component scores also report ten equal-mass bins in descending order with fractional ties. Report calibration bias on the selected 10% as well as overall. No test-set recalibration.

## Work, price and performance versus cost

Use the [measured call ledger](../review_or_resample/costs.md). Count every dispatched chain and retry, input, output, observed cached tokens, summed service seconds and amortized inference dollars. The first three calls to the same writer start together. Parallel stages cost the longest required chain, computed **inside** each assignment. Sequential draws add stages. Failed but launched calls count. Suppressed calls cost zero. Research enumeration, startup and actual acquisition spend belong in a separate ledger.

Charge all predictor-derived policies the same measured feature and prediction cost **on every valid case**, including cases that stop. Use recorded CPU seconds at the frozen illustrative rate USD 0.00001754 per second (one CPU at 0.0000131 plus 2 GiB at 0.00000222 each). Add measured feature wall seconds to estimated latency. If absent, use CPU seconds as a proxy and record the count. Precomputed vote disagreement, writer log probabilities and random routing add no model call or fitted-feature charge. Model loading, sorting, queueing and dynamic batching changes remain unpriced. The timing and rate are assumptions for deployment comparisons. They cannot establish service guarantees or actual billed totals.

**Matched spend is separate from matched review rate.** Within task and writer form points at zero (never, without feature overhead) and all six fixed capacities. For cost $K$ take targets
$K_0+q(K_{\mathrm{always}}-K_0)$
using natural always review without predictor overhead. Interpolate linearly between adjacent mean costs on each curve. This is an ex-post mixture of two frozen policies at a common mean spend. No selection rule sees individual future costs. Do not extrapolate beyond measured support. A zero reference span or unequal yields at identical costs makes the comparison undefined. Report spans, matched net gains, trapezoidal area under **correct decisions per input** and area divided by the common span. Include executed calls, logical tokens, estimated latency and dollars. Use dollars for paired matched-cost and normalized-area intervals. Interpolate separately inside every draw before averaging tasks. A cheaper intervention can leave the target unreachable.

## Paired inference and replay

Use 10,000 source bootstrap replicates with NumPy `default_rng(730109)`. Visit available corpus names in sorted order. For Stints visit family names in sorted order and keep all three worlds of each source together. For each stratum of $G$ sorted unique groups, sample a matrix of 10,000 multinomial count vectors with $G$ trials and uniform probabilities. Each group carries both writers, their identical unaided answers, all panels, assignments, interventions and predictions. Use these same multiplicities for every comparison. Recompute eligibility totals, quotas, cutoff tie fractions, the confidence median, matched random rates, ratios and cost interpolation in each draw. Hold fitted models fixed. No assignment, reader, slot or repeated world provides an independent source observation.

Combine effects with equal task weights **after** fitting the separate task and writer cutoffs. Macro ratios are means of task-specific ratios. Report each writer, their paired difference and an equal-writer mean. Keep the original task pair, three transfer tasks and all five published tasks separate. Exclude Stints from these means. Report leave-one-task-out sensitivities for the primary. For additional source links form connected components before intersection with the roster. Resample components within task, retaining each member's original weight. Use a separate `SeedSequence([730109, 1])` stream on changed strata, reusing original draws on unaffected tasks. Reject links across task or family strata.

Use linear quantiles at 2.5 and 97.5 percent **after paired subtraction**. A missing point is null. When a point exists but some replicates have undefined denominators or unreachable targets, report the point with null limits and count unavailable draws. The empirical intervals describe variation across sampled sources conditional on the fixed models, recorded draws, references and costs. Few nonzero contributions, a cutoff near a large tie or a zero-width interval call for caution. No inference about general gains across possible task populations or model retraining follows from this resampling.

### Reproduction interface

Only after the external seals and authorized local join, supply the [companion row format](../review_or_resample/reference/RUNBOOK.md) with recovery and [cost fields](../review_or_resample/costs.md), Stints `family`, and top-level `pred`, `confidence`, `feature_s` and optional `feature_wall_s`. A valid triple has one finite dictionary of frozen scores. Invalid triples carry no prediction or confidence and zero timing. Work from the repository root in the pinned Python environment.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m pytest -q studies/review_value/tests/test_evaluation.py
python -m studies.review_value.evaluation JOIN.jsonl NEW_AGGREGATES.json --links LINKS.json
```

The [entry point](evaluation/__init__.py) also accepts an iterable of rows and optional within-task link pairs. It returns aggregate JSON only. Check it against the [independent recount](audit_routing.py). Inspect `primary_pp` first. Then use `by_task[corpus][writer]` and `macro.new.olmo`. Keys ending in `_pp` use percentage points. Intervals are [estimate, lower, upper]. `curves` contains task-level outcomes and transitions by score and integer percentage string. `operating_10` and `absolute` retain original units, including proportions. `gain_pp` compares each ranker with never. `contrasts_pp` gives paired differences. `cost_matched_pp` and `normalized_area_gain_pp` compare gains over the never-review baseline on common dollar support. `actions_10_pp` gives alternate-action gains and differences. `sensitivity_10_pp` records within-stratum, format-complete and panel analyses. `undefined_draws` identifies interval limitations. Retain all failures and exploratory results alongside any favorable estimates.
