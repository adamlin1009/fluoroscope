# Final research decision

**Review or Resample? · Adam Lin · 28 December 2026 UTC · Investigation complete**

[Manuscript and appendix](../../studies/review_or_resample/report/paper.pdf) · [Registered comparisons](../../studies/review_or_resample/README.md) · [Evidence ledger](claims.md) · [Research archive](archive/README.md)

## What the evidence supports

On the five-task average, asking three other models to review drafts after a 2–1 split yielded **1.64 additional correct decisions per 100 original inputs** compared with taking three more samples from the writer (95% paired source interval 1.37 to 1.93). This met the [primary decision rule](../../studies/review_or_resample/preregistration.md). The gain was clear for OLMo and inconclusive for Qwen. The prespecified cross-writer criterion failed.

The [same readers answering independently](../../studies/review_or_resample/assessment.md) also outperformed further sampling. Compared with independent answers, review changed correct decisions by **−0.05 per 100** (−0.34 to +0.24), increased errors by 0.68 and reduced deferrals by 0.63. These are secondary comparisons. A comparison against resampling alone cannot say how much of the gain comes from reading the drafts. The informative control was to keep the alternative models fixed and measure both mistakes and abstentions.

In the [second registered comparison](../../studies/review_value/assessment.md), a learned estimate of net review benefit did not clearly improve on a learned estimate of writer error at the 10% quota. The difference was **+0.18 correct decisions per 100 inputs** (−0.26 to +0.56). Neither policy used this quota on unanimous cases. Many errors were unanimous, but that count alone cannot establish whether a reviewer would correct them.

## What remains unresolved

- **Draft visibility.** Both prompts used the same instructions. Content, advice framing and context length varied together. The aggregate interval permits a small gain or loss. [Exploratory verdict switches](../../studies/draft_visibility/findings.md) document offsetting changes without identifying a cause.
- **Transfer and cost.** The intervals describe variation across sources conditional on these recorded responses. They do not cover a new model population, a new generation run or a deployment workload. [Equal call budgets](../../studies/review_or_resample/costs.md) had different token and service costs.
- **Reference quality.** Agreement uses benchmark labels. The blinded annotation materials are designs only. There was no independent human validation. The additional implementation checks and skeptical reviews were AI-assisted work within the project. See [Appendix I](../../studies/review_or_resample/report/paper.pdf#page=27) for responsibilities and access limits.

## Why stop

Both registered decisions are complete. The same records can establish the measured contrasts but cannot separate the content of the draft from its framing and length, supply independent judgments or establish generality across writers. The [pairwise](../../studies/pairwise_audit/assessment.md) and [escalation](../../studies/escalation_audit/README.md) audits retain their own stopping decisions. Their examples do not strengthen the primary claim. Proposals recorded earlier are historical. No further collection or analysis is scheduled.

## Release boundary

Use the [v1.0.2 release](https://github.com/adamlin1009/review-or-resample/releases/tag/v1.0.2) and its [correction notes](#manuscript-corrections) for citation and reproduction. The [public build](../../studies/review_or_resample/publication/README.md) uses the committed summaries, and the [disclosure record](../../studies/review_or_resample/publication/privacy.md) describes what remains private. Raw model responses, private reference files, unregistered protocol drafts, model caches and individual annotation packets stay outside the release. The pilot’s natural-draft and controlled-advice outcomes remain blinded.

The original v1.0.0 tag records the repository rename and Adam Lin’s byline. Version 1.0.1 corrects the prompt description and expands Appendix I. It preserves the title, results, figures, preregistrations and original run identifiers. The [JudgeFolio manifest](judgefolio/frozen.sha256) fixes both root packaging files, and the [pre-inference commitment](../../studies/review_or_resample/manifests/commitment.json) fixes the study’s Python metadata and lockfile. [CITATION.cff](../../CITATION.cff) records the research release version separately.

## Manuscript corrections

**28 December 2026 UTC · v1.0.2.** Section 2 and Appendix A distinguish the accuracy of a fresh answer from the performance of a policy that can choose it. For Llama in [Kashani Motlagh et al., Table 4](https://arxiv.org/pdf/2609.30087v1#page=9), fresh answers scored below revisions on their own. A selector choosing between the draft and a fresh answer outperformed the same selector choosing between the draft and a revision.

Section 5 and the interactive article clarify how splits contribute to draft agreement. Every valid binary split contains both a correct and an incorrect draft. The majority contributes two drafts, and only pairs with both reader answers issued enter the agreement comparison. The article distinguishes rates per original input from rates per split.

Appendix B bounds the inclusion probability between zero and one, as the [registered rule](../../studies/review_value/estimands.md) and [implementation](../../studies/review_value/evaluation/ranking.py) already did. Appendix C states how the [parser](../../studies/drafts/prompts.py) counts bytes. Further edits clarify missing votes, the cross-writer criterion, timing and transfer comparisons, and correct punctuation and references. The release preserves every estimate, figure, preregistration and decision. No new model calls were made.

## Reader prompt correction

**28 December 2026 UTC · Manuscript preparation.** The [v1.0.0 archive](https://github.com/adamlin1009/review-or-resample/tree/v1.0.0) incorrectly describes the unaided readers as receiving different instructions in some summaries. That wording also appears in earlier exploratory notes about draft visibility and the blind reviewer control. This correction applies wherever those descriptions refer to the same generation bank.

The [frozen prompt function](../../studies/drafts/prompts.py#L53-L59) uses the same reader instruction, task, evidence and output format for both conditions. The [evaluation worker](../../studies/review_or_resample/engine/slot_wire.py#L87-L91) inserts one block with the heading `Anonymous advice:` and the assigned draft only for the advised condition. The worker [bundled these files](../../studies/review_or_resample/engine/binding.py#L139-L146). Both digests match the [pre-inference commitment](../../studies/review_or_resample/manifests/commitment.json). A [regression test](../../studies/review_or_resample/publication/test_arxiv.py) checks both rendered messages for all three readers on invented input.

The comparison estimates the change under the complete advice block. It cannot distinguish the influence of the verdict, rationale, heading or additional context. The separate instruction-order probe changed the writer prompt. This clarification affects no recorded response, numerical estimate, hypothesis or decision. The versioned archive remains available unchanged.
