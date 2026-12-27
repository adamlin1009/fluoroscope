# Source overlap and information available to the predictor

## Decision before reading staged texts

Apply [the audit](../leakage.py) to the full ranked lists together, before tokenizer checks,
tier selection, generation or scoring. Use only the six unlabeled input fields, archived
source links and adapter sensitivity links. Require unique item IDs, one row per published
group and every link endpoint. Reject extra fields and any task missing its verbatim source
or query. The separate racing challenge has three
worlds per group with a shared claim. Keep them together and leave them out of this lexical
graph. Its [adapter](../adapters/stints.py) checks cross-group overlap separately.

The [reserve reconstruction](../adapters/reserve.py) screens previously used pages and
passages, preserves the original groups and checks the supplied ranks. Include the evaluated
prefixes, all four pilot cohorts including unused reserves, and all archived exclusions in
the prior set. Even an already excluded case can link other sources. Load all five edges in
the [historical audit](../../drafts/source_links.json).

1. Normalize by Unicode NFKC, case folding and maximal alphanumeric runs, in order. For the
   archives use the table or passage body and compare normalized titles separately. For
   SEM-TAB-FACTS read cell text in order, excluding HTML, span attributes and surrounding
   metadata. Use the SciTail premise and RuleTaker theory. Include queries with at least
   eight words and at least five distinct words, except RuleTaker queries. Compare fields
   across roles as well as within roles. A repeatedly generated elementary question alone
   is weak evidence of a shared theory.
2. Form sets of consecutive five-word strings, using all words as one string when shorter.
   Compare all pairs of fields from different groups. The sparse product counts exact set
   intersections in blocks. The Jaccard denominator is the union size. For containment
   divide by the smaller set size and require at least eight distinct strings in that set.
   This guards against treating one stock phrase in a larger text as a reused document.
3. Join strong components by historical links, equal archive titles, equal normalized
   fields, Jaccard ≥ 0.80 or containment ≥ 0.80. For broad components include those edges,
   either ratio ≥ 0.65 and every adapter sensitivity edge. An adapter can capture links
   through other members of the source, repeated short claims or lower task-specific
   thresholds. Compute both transitive closures before removing anything.
4. Exclude every candidate in a broad component touching a prior group. Next exclude all
   sides of any remaining broad component that spans published corpora. This preserves
   corpus-stratified resampling. Within each remaining strong component keep the earliest
   ranked input. Apply later context and tier filters in rank order. Never promote a
   removed duplicate if the earlier item fails a subsequent check.
5. Project each broad component onto the final retained groups for the linked sensitivity
   resample. A spanning star suffices. Keep paths through omitted intermediate groups.
   Sampling a component once includes all its retained sources, both writers and all their
   associated calls. The original two studies remain unchanged.

Use `audit(ranked, prior, prior_links=historical, extra_links=edges)` with a mapping of
corpus to ordered input rows, the concatenation of `previous.jsonl` and `excluded.jsonl`,
the historical JSON list and all adapter link pairs. Call `.select(ranked)` before
filtering and `.links_for(final_groups)` afterward. The selector verifies the original
ordering and row contents. The [artificial tests](../tests/test_leakage.py) include an
independent all-pairs calculation with exact fractions, threshold boundaries, projected
links, short templates, world grouping and invalid inputs.

## Pre-acquisition check on 27 December 2026 UTC

The staged archive supplied 4,436 prior groups and 95 earlier exclusions. Across the
published corpora the scan compared 15,603 evidence fields and 10,573 qualifying queries.
It found six strong and three weaker containment matches between bodies, plus four weaker
Jaccard matches between queries. These counts include links among prior or excluded groups.
The five historical links and 70 adapter edges enter the graph separately and can overlap
the lexical matches.

| Corpus | Staged groups | Prior or excluded link | Cross-corpus link | Remaining groups | Sensitivity edges |
|---|---:|---:|---:|---:|---:|
| TabFact | 2,295 | 1 | 0 | 2,294 | 1 |
| BoolQ | 2,710 | 4 | 1 | 2,705 | 0 |
| SEM-TAB-FACTS | 420 | 0 | 0 | 420 | 24 |
| SciTail | 1,228 | 0 | 1 | 1,227 | 5 |
| RuleTaker | 4,419 | 0 | 0 | 4,419 | 0 |
| Racing challenge | 800 | 0 | 0 | 800 | 0 |

The cross-corpus match joined a BoolQ passage and a SciTail premise. Drop both. One
precautionary BoolQ exclusion, reserve rank 1431, links to the already excluded 2892.
Neither rank was in the evaluated prefix. No additional within-corpus duplicate removal
was needed. Among the remaining groups, 14 broad components linked 44 groups in total,
with maximum size nine. Counts here precede context and tier checks. Project the links
again on the final roster. Any change to a staged representative requires a fresh scan.

A second local implementation used separate normalization and table extraction, an
inverted index and graph traversal. For each shorter set of size `n` it indexed the
`n − ceil(0.65 n) + 1` least frequent strings. A qualifying longer set must hit this
prefix because the remaining strings alone cannot meet either threshold. Full set
intersections then verified candidates. It reproduced all 13 lexical matches, the seven
group exclusions and all 30 spanning edges. In the development subset the only direct
match between two evaluated sources was already in the historical linkage graph.
No pilot keys, new or old predictions or reference labels entered these checks.

## Limits

This screen compares the actual staged representatives. Unselected group members outside
the adapters' own comparisons, paraphrases, translations and unidentified shared sources
may escape detection. Removing punctuation can conflate distinct quantities. Related
wording can also occur in unrelated sources. Conservative exclusion changes the target
population. Public training splits may already be familiar to the models. No overlap
audit here measures pretraining exposure or establishes independence of all sources.

## Predictor checks

On all 11,072 staged published inputs the predictor's text splitter retained the full
source and reproduced the exact stripped query. For the 2,400 synthetic tasks it retained
the evidence and claim plus the fixed instruction after the claim. This affects the
challenge's query features. No score was generated for any staged task in this audit.

The [feature extractor](../../review_value/predictor/features.py) accepts only a task,
three delivered texts and three binary verdicts. In an independent synthetic check, replacing
all 30 held-out tasks, drafts, votes and transition targets left the learned projection,
training features, standardization and fitted parameters on 200 training cases unchanged
at fixed hyperparameters. All 28 returned quantities were invariant to all six joint slot
permutations for each held-out case. Twelve attempted extra fields were rejected. The
question-only, no-source and no-vote ridge scores were invariant to changes in their
respective withheld inputs.

The no-vote check changes the explicit numeric votes. Reasons can still reveal the writer's
stance. Question wording and format can identify a benchmark even without a corpus tag.
The feature schema alone cannot distinguish the three deployment slots from three
handpicked drafts or prove that the call site supplied the original natural verdicts.
Verify the prospective projection against original slots 0–2 before opening outcomes.
Never condition prediction or eligibility on the remaining draws, reviewer availability,
format recovery or correctness. Retain invalid triples as deferrals in the denominator.
Selecting an exact fraction within a corpus uses the batch's unlabeled scores. This
requires a batch or an independently calibrated threshold for future online deployment.
