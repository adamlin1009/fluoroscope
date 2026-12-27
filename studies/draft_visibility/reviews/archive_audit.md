# Independent review of the draft visibility analysis

27 December 2026 UTC · Local code review and invented data only

**Judgment.** The corrected implementation supports a descriptive comparison of the two recorded interfaces on the original split rule. Keep the result exploratory. The [earlier study](../../review_or_resample/assessment.md) had already reported the net yield, joint issuance decomposition, recovery result and increase in agreement with wrong drafts. The new reader contrasts, mixed panels and source-based checks can explain those totals. They do not supply fresh validation.

I reviewed [DV1](../retrospective.md), the [archive adapter](../archive.py), [transitions](../transitions.py) and [resampling](../retrospective.py) against the original [decision rules](../../review_or_resample/estimands.md), [agreement definitions](../../review_or_resample/explanation.md) and [decoder](../../review_or_resample/analysis.py). I did not open participant files, underlying examples, private verdicts or keys. The numerical checks below concern invented data. This review cannot certify the private join, actual reported aggregates or correctness of the original references.

## Findings and resolution

1. **Source alignment mattered for linked clusters.** The original decoder sorts decisions by input ID. Its array of unique group names is independently sorted. For input IDs a, b, c with source groups z, x, y, attaching x, y, z directly assigns every group to the wrong row. This leaves unlinked point means unchanged but can separate linked questions across folds or resample the wrong outcomes together. The lead corrected the indexing to `t.groups[t.group_index]` and added a row-by-row check against the roster before forming components for resampling. Use only the corrected run for linked intervals and rankings.
2. **Abstentions break the complement of correct yield.** A fall in correct output need not imply more wrong answers. The revised reader code computes both outcomes separately for each side of the within-start comparison, along with both changes from the unaided response. It checks the balance identity on every eligible start. The assigned verdict still travels with a particular text, rationale and instructions.
3. **Channel pairing and sign thresholds.** Natural and recovered skill estimates initially consumed successive independent bootstrap samples. The revised code reuses each set of fold draws across channels. A reference flip can also bring an effect exactly to zero without reversing it. The sensitivity calculation now reports both thresholds. With two contributions of −0.01 that each become +0.01 under a flip, one flip ties and two reverse.
4. **Common-source writer comparison.** With independent uniform starts and split probabilities s and t for the two writers, a source contributes st to joint eligibility. Its first writer's split-weighted effect contributes that effect times t to the joint numerator. This matches the added calculation. The comparison emphasizes sources where both writers frequently split. It is post hoc and need not reproduce either writer's own split effect.

## What to say about the outcomes

**An agreement shift can reflect how much room there is to move.** In a [tested counterexample](../tests/test_independent_archive.py), the unaided reader is right four times in five. The reader repeats every assigned verdict, with balanced exposure on every input. Agreement with correct drafts rises 20 percentage points. Agreement with incorrect drafts rises 80 points. Yet the reader follows both types on 100% of opportunities to switch. A 60-point asymmetry here gives no evidence of a preference for bad advice.

- Keep the original assignment-weighted agreement comparison on jointly answered calls separate from the equal-side comparison within each split. The latter retains unanswered calls. Give the denominators for initially right and initially wrong readers. Unanswered calls are a third outcome.
- In the panel tables, `issuance_delta` is the **correct-yield contribution** of transitions between deferral and correct. The overall change in issuance is `−change_defer`, which also includes transitions between deferral and wrong. The nine split cells per screened input sum to split mass. Only the conditional cells sum to one. Shared stops and invalid starts cancel from differences.
- An ordering by unaided correct yield can reflect reply availability. Each reader's spoil rate conditions on its own initially correct opportunities, so readers face different case mixes even on a shared test fold. Cross-fitting separates sources used for ranking from sources used for assessment. It cannot remove this selection or support inference to a population of models. Rankings near ties can change abruptly. Treat their bootstrap intervals as descriptive.
- Mixing exposed and unexposed votes reuses isolated responses. Majority voting and the rule requiring all three votes can create nonadditivity on their own. The result cannot distinguish interactions between readers, specific reliance on a verdict or the effect of changing instructions.
- Symmetric flips and worst-case flips quantify sensitivity under stated binary replacements. They cannot estimate an error rate or validate reference quality. A prospective audit should preserve the common reference for both writers, policies and all assignments of the same question.

## Independent checks

[Seven invented-data tests](../tests/test_independent_archive.py) passed alongside the five existing transition checks. They use deliberately different input and group order, both raw reference values, incomplete starts, an unavailable reader despite two matching votes, and constrained recovery. Direct scalar counting covers all 120 ordered assignments and eight visibility masks. Separate calculations check equal-side correct and wrong outcomes, all 128 label patterns for seven sources, the negative-to-zero threshold, the agreement counterexample and both directions of a linked two-fold ranking over 48 paired resamples. The implementation's separate scalar recount on the closed bank covers the natural split panel. It shares the expansion decoder.

Run from the repository root with the locked local environment.

```bash
uv run --offline --no-sync python -m pytest -q studies/draft_visibility/tests/test_independent_archive.py studies/draft_visibility/tests/test_transitions.py
```
