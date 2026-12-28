# PA1 · What the archive can establish

[A, B and the question](README.md) · [Plan](plan.md) · [Methods](methods.md) · [Tradeoffs](decision.md)

## What was counted

The unit at entry is a question, with both writers. Each six-draft bank supplies 20 overlapping three-draft starts. A valid 2–1 split triggers review. Invalid writing defers. Unanimous writing stops. The latter two actions are common to both policies. All response tables used here were generated in earlier studies.

| Published task | Inputs | Linked groups | Δ wrong unanimous / 1,000 splits |
|---|---:|---:|---:|
| TabFact | 2,000 | 1,999 | +0.454 |
| BoolQ | 2,000 | 2,000 | −0.216 |
| SEM-TAB FACTS | 420 | 396 | +1.134 |
| SciTail | 1,227 | 1,222 | −1.167 |
| RuleTaker | 2,000 | 2,000 | +0.705 |

Each task's interval includes zero. We excluded the separate synthetic stress population. Of 305,880 starts, 10,097 had invalid writing, 189,351 stopped correctly, 47,994 stopped incorrectly and 58,438 split. Qwen contributed 13,458 splits and OLMo 44,980. At least one start split on 3,869 inputs in 3,862 groups. Raw counts and analysis weights differ. We assign equal task and writer weight at entry and **then** condition on reaching the stage. The weighted split frequency was 18.152%. OLMo supplied 78.14% of that mass. [Raw counts](results/counts.csv) · [All estimates and denominators](results/policies.csv) · [Paired intervals](results/contrasts.csv)

| Per 1,000 incoming | Correct majority A / B | Wrong majority A / B | Defer A / B | Unanimous A / B | Wrong unanimous A / B |
|---|---:|---:|---:|---:|---:|
| Review stage alone | 114.068 / 113.938 | 62.874 / 63.004 | 4.578 / 4.578 | 69.011 / 69.036 | 18.128 / 18.076 |
| With writer stops | 751.012 / 750.883 | 214.425 / 214.555 | 34.563 / 34.563 | 857.506 / 857.532 | 169.679 / 169.627 |

The service changes wrong unanimous decisions by **+0.052 [−0.113, +0.221] per 1,000 arrivals**. Conditional on unanimity, the two service error rates were 197.875 and 197.809 per 1,000. Counting failed starts as absent would change the deployment question. The [primary split estimate](README.md) uses a different denominator.

## Where the effect goes

![Opposing contributions by writer correctness and by task](results/cancellation.png)

[Vector figure](results/cancellation.pdf) · [Strata](results/strata.csv) · [Heterogeneity](results/heterogeneity.csv) · [Movement](results/movement.csv)

- On complete grids A changed the probability of a YES majority relative to B by **4.311 [4.073, 4.566] percentage points** in absolute value on average. Among these grids 13,246 moved, including 6,293 missed by comparing fully shared with fully distributed assignments. Weighted movement prevalence was 25.52%. The mean feasible range allowing a different pair-uniform law per grid was 5.671 points. None of these quantities is the gain from a deployable policy.
- Split-stage wrong unanimity moved in opposite directions where the writer majority was correct (+9.099 [7.660, 10.609] per 1,000) and incorrect (−10.842 [−12.457, −9.209]). A reference is required to use that partition. Among source groups, 629 contributed positively and 668 negatively.
- Qwen gave +1.820 [−0.464, +4.106] and OLMo −0.144 [−1.131, +0.861]. The difference was +1.964 [−0.519, +4.444]. Omitting one task at a time moved the pooled estimate between +0.115 and +0.570. Between-task variation and writer conditioning constrain extrapolation.
- Rotating the odd draft forward versus backward gave +0.489 [−0.084, +1.056] wrong unanimous decisions per 1,000. Complete-grid mean absolute YES movement was 2.719 points. The directional cycle is a further descriptive check. [Order checks](results/schedule.csv)

### Is it copying?

Literal copying produces +12.891 wrong unanimous decisions per 1,000, about 45 times the observed signed change. Grids on which all nine votes match their drafts accounted for 8.59% of split mass but contributed +0.897 per 1,000 across splits. The rest contributed −0.611. Agreement alone cannot tell whether a reader copied or independently reached the same verdict. A control retaining only the verdict distinction left a residual of +0.048 [−0.289, +0.396]. The residual after independently shuffling reader identities within each column was +0.643 [−0.017, +1.324]. [Controls](results/controls.csv) · [Case mix](results/case_mix.csv) · [Reweighting](results/noncopy_mix.csv)

### Failures change the identity

Of the 58,438 split grids, 54,238 were complete. Among these Δ wrong unanimity was +0.384 [−0.552, +1.364] and Δ majority correct was exactly twice as large, with equal acceptance. The incomplete grids gave −1.052 [−3.552, +1.361]. Their weighted contributions were +0.358 and −0.072 per 1,000 splits respectively. The logs do not support assigning every failed parse a motivation.

There were 699 distinct failed used cells in 537 writer banks, all at Mistral, reused in 4,631 start positions. Enumerating 1,574 bank completions with one binary answer per failed cell shared across starts gives the range **[−0.326, +1.039]**. Allowing independent completions of reused cells loosens it to [−0.577, +1.291]. The archived recovery rule gave +0.418 [−0.474, +1.370]. These are three different questions. The ranges for completions do not incorporate sampling uncertainty. [Failure census](results/fill_census.csv) · [Bounds](results/completions.csv) · [Recovery](results/recovery.csv)

## Does an effect recur on new drafts?

The [additional plan](repeat_plan.md) uses two disjoint triples **within** six existing slots. Both halves must split. This conditioning favors frequently disputed cases. It is a check on disjoint starts in the archive, with neither independent new readers nor a second run of a fixed draft. There were 15,390 eligible partitions in 2,035 groups. For each partition multiply the signed effects on wrong unanimity across halves. In units of 10⁻⁴ the estimate was 1.710 [0.229, 3.220]. The simultaneous interval over 12 checks was [−0.303, +3.722]. At least one half matching its assigned verdicts exactly accounted for 89.45% of the net product. When both halves departed, the estimate was 0.209 [−0.559, +0.975]. Small evidence of recurrence on one pointwise check is inadequate to support a reliable noncopy effect. [Products](results/disjoint.csv) · [Support](results/disjoint_support.csv) · [Simultaneous checks](results/disjoint_stability.csv) · [Independent audit](reviews/final.md)

## Earlier archive

In the earlier **scored** 2,900 cases, 44 of 156 complete natural TabFact splits moved and 5 of 33 BoolQ splits moved. Comparing shared and distributed missed 16 and 3. Bounds inferred without opening the grids had been 23–45 and 3–5. Mean absolute YES movement was 5.128 and 2.357 percentage points, compared with signed changes of +0.142 and −0.337 points in majority correctness. The controlled two-correct-one-wrong advice comparison uses the label to build its stimulus and cannot be used as a deployment estimate. The unscored pilot was never opened. [Recount](results/history.csv) · [Definitions](methods.md)
