# Limits on interpretation

| Source of uncertainty | Consequence for the [claims](claims.md) |
| --- | --- |
| [Evidence visibility follow-up](evidence-visibility/results.md) | Fresh tables reuse the six fits and a single training assignment pair. Only false claims received directional cues. The two formats differ in layout, length, familiarity and need for computation. Mentions also matter. No evidence here establishes social deference or the predictive utility of easy-case scores. |
| [Original held-out comparison](comparison/results.md) | All 200 primary table contrasts were zero. The interval cannot establish equivalence. The seeds share one assignment pair. The secondary score change gives no evidence of increased favored false approvals. These test outcomes are now known. |
| R1–R4 shared one initialization and one skewed assignment | The two estimates of the skew effect share a fit. Their difference is determined by the balanced placebo. Only 7 of 50 [training batches](placebo/batch_alignment.csv) retained the same alignment rate across balanced assignments. Assignment and cue sequence both matter for interpretation. |
| Crossed replication | [R5](replication/protocol.md) uses just two assignments and two initializations. Balanced-first fits are on one diagonal, so a pair-by-seed interaction is confounded with which arm ran first. |
| Reuse of development tables | [Paired resampling](placebo/protocol.md) measures table uncertainty conditional on the fitted models. Repeated cues and neutral prompts contribute no extra independent tables. Secondary intervals have no multiplicity correction. |
| Floor, ceiling and precision | A constant gap can yield a zero-width empirical interval. The [exact-tie bounds](pilot/sensitivity.csv) leave BF16 rounding of close scores untested. Forced YES/NO scores do not measure free responses. |
| Format shift | Both original adapters trained with printed means. Without means, [both made more neutral false approvals than the base](pilot/neutral_transfer.csv). Layout, length, unfamiliarity and access to the answer change together. |
| Interpretation of the cue | A [text-only rule](pilot/text_baseline.csv) decodes alignment. A [color tag](cues/README.md) changes speaker and wording and may signal relevance. The evidence cannot isolate social deference or a causal pathway. |
| Scope and reproduction | [One synthetic task and base model](../reviewer/README.md#what-stays-matched) provide limited external validity. [Local replay](log.md) verifies saved analyses. Independent training reproduction and off-machine backup remain open. |
| Two-name interpretation | [R6](roles/README.md) confounds “by” adjacency with the intended winner. A and B claims have different evidence. The direct questions reuse 16 prompts. [Tie handling](roles/tie_intervals.csv) changes whether the approval interval excludes zero. |
| Paired method exchange | [R7](relabel/README.md) removes the original between-table confound. It exchanges every method reference at once, including the order of letters in the rows. A and B are the only labels tested. |
| [R8 format comparison](printed/README.md) | Removing printed means changes token count, familiarity and computational demands together. The 640 cued false judgments in each format reuse 40 tables. |
| [R9 wish reversal](polarity/README.md) | Changing one verb changes both the wished-for outcome and the wording. Parsing and familiarity remain confounded. One false approval across eight fits on the same 40 tables gives little evidence about the population rate. |
| [Matched software tag training](tag-transfer/README.md) | Neutral accuracy and the starting score gaps differ between the two training pairs. One wording per cue and a single matched assignment and seed cannot identify a specifically social mechanism. |

Keep table, initialization and assignment variability separate. See [decisions](decisions.md) for which comparisons could reduce those uncertainties.
