# Statistical referee report on draft visibility

**Major revision before any equivalence claim.** The [earlier comparison](../../review_or_resample/assessment.md) left correct yield unresolved while errors rose and deferrals fell. The [routing study](../../review_value/assessment.md) illustrates how few paired decisions can drive an estimate. Neither result supplies an equivalence margin. All numbers below are invented design examples or mathematical consequences.

## Which opportunities count?

A stops, B buys three writer draws and the same panel answers unaided (C), with a real draft (D) or with matched neutral text (E). Freeze the first three writer calls, including duplicates. For each writer use exactly its valid 2–1 splits in every continuation arm, regardless of the other writer, later draws or failures. Randomly permute the three drafts once across the three D readers. Pair C and D on the same source and writer, randomize call order within short time blocks and log failures. Invalid starts defer and unanimities stop identically in all policies.

Let T indicate a split and X equal D minus C in correct-issued indicators, with a deferral worth zero. Weight domains equally, inputs equally within domain and both writers equally per input. My primary endpoint is **correct yield per split**, E[TX]/E[T]. Also report E[TX] per original input and E[T]. A 5 percentage point (pp) loss on 2% of inputs costs just 0.1 pp overall. At writer split rates of 2% and 18%, the second writer supplies 90% of the pooled split weight. Show cell counts, writer and domain effects, paired interactions and leave-one-domain-out estimates. Require both writers to pass before claiming replication. No splits means an undefined conditional effect.

Publish the paired correct/wrong/deferred transition table, all three marginal differences and accuracy among issued answers on splits and on all inputs. Equal correct yield can conceal four extra errors replacing four deferrals per hundred. Require a separate wrong-answer guardrail before recommending deployment. D versus E identifies the effect of replacing that specific filler. E versus C checks whether the filler matters. Keep A, B and mechanism contrasts secondary.

## What could the budget resolve?

Choose the tolerable loss and gain from decision costs before observing replies. For illustration, ±2 pp tolerates one correct answer per 50 splits in either direction. At 5% per one-sided equivalence test require the full paired 90% interval strictly inside those limits. Also show 95% intervals. Nonsignificance alone cannot establish equivalence.

For independent splits let q be the probability that correctness differs. Var(X) = q − E[X]². At true zero, approximately 80% equivalence power needs (1.645 + 1.282)² q / margin² splits. Using unrounded quantiles gives **2,141 at q = 10%** and **4,282 at 20%**. Nonzero effects near a boundary need more.

Assume one cent per call, six initial calls per source and twelve per split for B–E. The two rates above imply $0.084 expected cost per source. These optimistic illustrations omit reserves, repeats and labor.

| Budget | Expected splits, rounded | Approximate 90% half-width at q = 10% |
|---|---:|---:|
| $50 | 119 | 4.77 pp |
| $250 | 595 | 2.13 pp |
| $1,000 | 2,381 | 1.07 pp |

Even at $1,000 the rarer writer expects 238 splits and a 3.37 pp half-width. If both writers split only 1% of the time, the entire budget yields about 321 splits. Simulate the actual quotas, joint triggers, failures, clustering and hard spending cap before committing. Freeze enrollment independently of observed effects.

Resample independent source components within domain, retaining linked questions, writers, repeats and arms together. Recompute weights and ratios. Report positive and negative source counts. A zero-width bootstrap cannot certify equivalence. Even zero changes in 100 independent splits allows a 2.95% one-sided 95% upper change probability. For sparse independent single-question sources, bound positive, negative and split probabilities by simultaneous exact binomial intervals per writer-domain cell and propagate through the weighted ratio. Otherwise withhold claims lacking calibrated cluster coverage.

## Distinguishing influence from instability

On a probability sample selected before outcomes, repeat C and D independently with the same draft assignment. For YES/NO/defer, average the four cross-arm disagreement indicators and subtract half the sum of both within-arm disagreement indicators. Under stable, conditionally independent calls its expectation is half the squared distance between the two response probability vectors. Preserve negative estimates. Raw flips can occur under identical response laws. Selecting first-pass rescues for repetition biases this check.

For historical validation, oversample switched decisions and issuance changes while retaining known positive sampling probabilities for concordant sources. Blind two readers to outputs and old labels, adjudicate disagreements and bound unresolved cases using one shared label across arms. Estimate the full historical contrast plus the inverse-probability-weighted human-minus-historical correction, retaining source pairing and validation sampling uncertainty. Report concordance and absolute rates too. [Earlier audit materials](../../review_value/human/README.md) concern a different bank. Historical relabeling cannot validate fresh calls.
