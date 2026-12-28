# Research archive

[Review or Resample?](../../../README.md) · [Final decision](../closeout.md) · [Claims](../claims.md) · [Negative results](../negative-results.md) · [Chronological log](../log.md)

The [manuscript](../../../studies/review_or_resample/report/paper.pdf) reports two preregistered comparisons from one collection. This archive separates the earlier experiments, supplementary analyses and proposals from those results. The records retain their original paths, study names, model identifiers and stopping rules. Historical instructions to train, score or collect data describe the original work. The investigation is complete.

## Drafts, decisions and oversight

[Study summaries and figures](review.md)

| Investigation | Evidence and decision |
|---|---|
| [Blinded feasibility pilot](../../../studies/drafts/results/v2/PILOT.md) | Assignment sensitivity and compute estimates only. The pilot's draft and advice outcomes remain unscored against references. |
| [Shared or distributed drafts](../../../studies/draft_eval/assessment.md) | The two-task evaluation missed the predicted improvement on TabFact. Its [adaptive policy](../../../studies/draft_eval/preregistration.md) was secondary. [Report](../../../studies/draft_eval/report/study.pdf) |
| [Error prediction from internal states](../../../studies/review_value/whitebox/assessment.md) | A development test found predictive information. The controls left the proposed mechanism unresolved. |
| [Draft visibility](../../../studies/draft_visibility/findings.md) | Exploratory [verdict switches](../../../studies/draft_visibility/switch.md) and [matched explanations](../../../studies/draft_visibility/terminal.md) reuse the main collection. The [advice block](../closeout.md#reader-prompt-correction) changes framing, content and length. |
| [Panel dependence](../../../studies/pairwise_audit/assessment.md) | The mathematical example established possibility. The measured effect was small and uncertain. [Stopping decision](../../../studies/pairwise_audit/decision.md) |
| [Escalation-only audits](../../../studies/escalation_audit/README.md) | Archived comparisons, identification limits and a simpler paired alternative. The proposed trial did not proceed. |
| Human and frontier validation | [Earlier annotation design](../../../studies/review_value/human/README.md), [main audit design](../../../studies/draft_visibility/human.md) and [frontier proposal](../../../studies/draft_visibility/frontier.md) document preparation only. No human validation or frontier replication is claimed. |

## Selecting and combining judges

[Study summaries and figures](judges.md) · [Interpretation](../assessment.md) · [Reproduction guide](../audits.md)

- **Selecting one judge.** [JudgeFolio](../judgefolio/assessment.md) cleared the history-matched single judge on average but fell short of the hindsight winner. [Five-judge selection](../judge-selection/README.md) · [Tied rules](../judge-ties/README.md) · [Audit transfer](../audit-transfer/README.md)
- **Presentation.** [Order pilot](../order-assignment/README.md) · [Consensus and majority](../consensus/README.md) · [Order permutations](../ensemble/README.md)
- **Who should override a vote?** [Minority information](../local-information/README.md) · [Exceptions](../monotone/README.md) · [Dissent](../dissent/README.md) · [Committees](../committee/README.md) · [Reward comparisons](../reward/README.md) · [Audit of overrides](../override-audit/README.md)

## Reviewer training and evidence

[Study summaries and figures](training.md) · [Original methods](../../reviewer/README.md) · [Held-out comparison](../comparison/results.md)

All six final adapters rejected every false claim in the held-out comparison with printed means. The predicted increase in false approvals failed. The following records keep that endpoint separate from development results.

| Subject | Records |
|---|---|
| Training designs | [Pilot](../pilot/) · [Replication](../replication/README.md) · [Assignment](../assignment/README.md) · [Neutral prompts](../neutral/README.md) · [Placebo](../placebo/README.md) · [Risk](../risk/README.md) · [Scale](../scale/protocol.md) |
| Preferences and names | [Cues](../cues/README.md) · [Polarity](../polarity/README.md) · [Roles](../roles/README.md) · [Reversal](../reversal/README.md) · [Naming](../relabel/README.md) · [Mention](../mention/README.md) · [Wording](../wording/README.md) · [Tags](../tag-transfer/README.md) |
| Evidence manipulation | [Printed means](../printed/README.md) · [Visibility](../evidence-visibility/README.md) · [Swaps](../evidence/README.md) · [Selection](../selection/README.md) · [Transfer](../transfer/README.md) · [Fixed target](../centered/README.md) |
| Procedures and prompts | [Calibration](../calibration/README.md) · [Procedure](../isolation/README.md) · [Placement](../placement/README.md) · [Layout](../layout/README.md) · [Order](../order/README.md) · [Crossover](../crossover/README.md) |
| Sources and verification | [Published tables](../evidence-source/README.md) · [Source audit](../sources/README.md) · [Verification](../forward/README.md) · [Writer design](../writer-design/README.md) · [Action pilot](../drafts/README.md) · [WikiQA review](../wikiqa/review-packet.md) |

## Research records

[Hypotheses](../hypotheses.md) · [Decisions](../decisions.md) · [Limitations](../limitations.md) · [Reviews](../reviews/README.md) · [Literature](../literature.md) · [Development tools](toolkit.md) · [Earlier project overview](https://github.com/adamlin1009/review-or-resample/blob/3bd9cdf409027aad38d59df22704a12639b238ea/README.md)

## Reproducing older records

Start with each study's own instructions and lockfile. The [pilot checker](../../../studies/drafts/README.md#verify-the-public-checkpoint) verifies the released counts without the private input cache. Two pilot tests require that cache. The [supplied table fixture test](../../../studies/review_or_resample/reference/test_changes.py) expects the original proposal's `tasks.jsonl`. These files are outside the [manuscript build and test suite](../../../studies/review_or_resample/publication/README.md).

Some historical references require publisher or browser access. The [visibility log](../../../studies/draft_visibility/log.md) is the public record for a proposal cited in the panel review. The unfinished collection protocol was never registered. The [original audit citation](https://web.archive.org/web/20241119204122id_/http://www.asasrms.org/Proceedings/papers/1998_003.pdf) for adaptive sampling is available from the Internet Archive.
