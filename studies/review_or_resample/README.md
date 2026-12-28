# When drafts disagree, who gets the next three calls?

**Adam Lin** · [Review or Resample?](../../README.md) · Study 1

[Manuscript and appendix](report/paper.pdf) · [Assessment](assessment.md) · [Interactive article](https://adamlin1009.github.io/review-or-resample/) · [Offline article](report/index.html) · [Tables](report/tables.zip) · [Rebuild](publication/README.md) · [Review and limitations](publication/review.md)

[Preregistration](preregistration.md) · [Log](log.md) · [Study 2](../review_value/README.md) · [Content lock](manifests/commitment.json) · [Reviewer objections](protocol/review.md) · [Transfer tool](publication/external.md)

The two investigations share one prospective collection. We observe the outcomes of asking for help and of spending additional calls on the same writer. We separate gains in correct answers from the effects of changes in coverage. The earlier [draft review study](../draft_eval/assessment.md) used a different evaluation set.

**Evaluation complete.** On five tasks, review after a split gained 1.645 percentage points per original input over drawing three more responses (95% source interval 1.370 to 1.926). The OLMo estimate was positive. The Qwen interval crossed zero. Relative to the same panel answering without drafts, review changed yield by −0.046 points (−0.339 to 0.245). The [public estimates](results/manifest.json), [pre-join audit](predictions/audit.md) and [numerical checks](results/primary_totals.json) preserve both decisions.

## Decision 1 · Who should answer after a 2–1 split?

Two writers, Qwen3-8B and OLMo-2-1124-7B-Instruct, each generate six independent drafts. On each possible three-draft start, both policies keep unanimous votes and defer if any starting vote is unavailable. The comparison is on all inputs, including these unchanged decisions.

- **Review** gives each of Llama 3.1, Gemma 2 and Mistral one of the starting drafts and the source. It takes their majority. Every one-to-one assignment has equal probability.
- **Resample** takes three further writer votes and combines them with the starting three. A 3–3 tie gets half credit. Missing required votes defer.
- **Controls** include the same panel with the source alone, early stopping, individual models, a larger reader, different panel compositions, failure recovery and a complementary trigger using the other three draws.

X1 compares correct answers per original input, averaging the two writers equally within source and then the five published tasks equally. The [companion study](../review_value/preregistration.md) has a separate primary comparison. The [controlled table edits](sources/stints.md) belong to neither primary.

## Audit trail

| Item | Evidence |
|---|---|
| Inputs and selection | [Source adapters](adapters) · [Eligibility and versions](sources) · [Roster](manifests/roster.ndjson) · [Overlap audit](reviews/leakage.md) |
| Starting proposal | [Supplied runbook](reference/RUNBOOK.md) · [Decisions and deviations](log.md) · [Mathematical audit](reviews/math.md) |
| Execution | [Model revisions, batching, budget and release](protocol/execution.md) · [Jobs](engine) · [Systems review](reviews/systems.md) |
| Analysis | [Estimands](estimands.md) · [Assignment implementation](analysis.py) · [Work and cost](costs.md) · [Corrections and harms](explanation.md) |
| Verification | [Integer replay](recount.py) · [Second bootstrap stream](public_check.md) · [Limits on public verification](publication/privacy.md) |
| Interpretation | [Nearest work](publication/precedents.md) · [Statistical counterexamples](publication/cautions.md) · [Exploratory allocation contrasts](publication/diagnostics.md) |

## Try the method

[One-task example](publication/external.md) runs locally on four invented inputs, including two linked questions. It accepts any one writer and three binary readers. The [tests](tests) include source grouping, replay on corrupted inputs, missing votes and inspection of the label boundary. The main experiment uses locked one-time inputs, distinct from these examples. No live inference is needed to run the companion tool.
