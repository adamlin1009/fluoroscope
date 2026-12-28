# When should language models distrust their own consensus?

**Adam Lin** · [Review or Resample?](../../README.md) · Study 2

[Manuscript and appendix](../review_or_resample/report/paper.pdf) · [Assessment](assessment.md) · [Rate curves](../review_or_resample/report/value_or_risk.csv) · [Independent checks](../review_or_resample/publication/review.md) · [Rebuild](../review_or_resample/publication/README.md)

[Preregistration](preregistration.md) · [Theory and proof](theory.md) · [Development fit](development.md) · [Validation plan](estimands.md) · [Shared acquisition](../review_or_resample/README.md)

A question can be difficult for both the writer and the panel. High writer error risk alone need not identify questions where review will help. This study compares two ways to allocate the same review capacity. The question is which ranking gives more correct decisions, irrespective of the relative difficulty of predicting these two different targets.

**Evaluation complete.** On OLMo and three unseen tasks, value minus risk at 10% review was +0.179 percentage points per original input (95% source interval −0.256 to +0.557). The sign remains unresolved. Both rules assigned the full quota to split votes. See the [paired evaluation](results/routing.json.xz), [independent recount](results/audit_routing.json) and [numerical checks](../review_or_resample/results/primary_totals.json). We [committed forecasts](../review_or_resample/predictions/forecasts.json) before acquiring reader judgments. The earlier 2,900 scored Qwen examples served as development data. The technical pilot remained outside the study.

## Decision 2 · Which cases should receive review?

For each valid initial triple, the writer's majority is right or wrong. The panel can rescue, spoil, or defer. Its expected correctness averages the six permutations of one draft to each reader. A failed assignment retains its original mass.

- **Risk** predicts the chance of a wrong majority using the source, question and first three drafts.
- **Review value** predicts expected corrections minus newly wrong answers and losses of correct answers to deferral. It uses the same observable inputs. Fitting it also requires historical reviewer outcomes.
- **V1** compares the two at 10% expected review among valid starts. The primary transfer population is OLMo on SEM-TAB-FACTS, SciTail and RuleTaker, absent during fitting. Each task has equal weight. Invalid starts stay in the denominator. A positive difference over risk need not be a gain over stopping.

The [ranking implementation](evaluation) recomputes quotas in whole-source resamples. [A separate calculation](audit_routing.py) checks the allocation and signed changes. [Run a new audit](../review_or_resample/publication/external.md) with the [frozen predictors](predictor).

## Scope of the evidence

- [Earlier development outcomes](development.md) motivated a transfer test. A large fraction of historical mistakes were unanimous. These counts cannot establish the chance of an error given unanimity.
- [White-box analysis](whitebox/assessment.md) tested unanimous errors in a development split only. A prediction improvement relative to output confidence did not clear the prompt-state comparison. The intervention gate failed.
- [Perturbations](perturbations.md) require one separately priced writer chain. Additional samples and later reviewer votes cannot enter either direct forecast.
- [Novelty review](literature.md), [closest precedents](../review_or_resample/publication/precedents.md) and [adversarial critiques](reviews) limit what a positive comparison would establish.
- [Human review materials](human/README.md) and a [future frontier-model protocol](frontier.md) are prepared. Neither independent annotation nor frontier inference has taken place.
