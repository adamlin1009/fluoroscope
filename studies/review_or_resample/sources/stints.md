# Stints · holding the advice fixed while the table changes

This synthetic challenge tests whether a panel revises its verdict selectively when evidence changes. It is separate from the five published tasks. The frequency of a response on these deliberately chosen swaps says little about its prevalence on natural questions.

## Source and verification

The [supplied generator](../reference/stint_tables.py) uses seed 4820137. Each group has eight cars, two teams and three timed stints. The five claim families compare total time, number of fastest individual stints, lowest car total, number of times below 90 seconds and range of car totals. Ties are excluded. Python evaluates the generated numbers and SQLite evaluates a separate parse of the pipe-delimited evidence. A true claim maps to YES and a false claim to NO.

One unchanged claim accompanies three tables. Each edit swaps exactly two times in one column between different teams. The two edits use the same column, preserve its entire distribution and either reverse or preserve the truth of the claim. The [ingestion adapter](../adapters/stints.py) checks the two swaps, question identity, task IDs, group identity and the truth relation. Each individual table has a distinct ID. No pair of tables from different groups shared at least 80% of the smaller set of five-word source shingles. Repeated claim templates are intentional.

The local regeneration matched the [release hashes](../reference/SHA256SUMS), [full manifest](../reference/manifest.json) and supplied task bytes. All 2,400 tasks in 800 source groups passed ingestion. The source package was supplied for this study. No separate third-party dataset, participant responses or licensed sporting records entered this challenge. The generator and hashes permit reproduction without releasing local keys.

| Local artifact before final selection | SHA-256 |
|---|---|
| Ranked source records | `a5518ef0b93d0be65ceafe1875c9bfa52f9b1fef36926c7479bd56642996994a` |
| Local anchor and fourth-reader map | `675f4466ac160a5ef6160fd2290ad33313694f767f754510bf1705e2a5b50ab4` |
| Binary answer bank | `970de524a4e8d8e714b0b4e877e8625437cae24690820bb35d46949014f79a59` |
| Local pairing keys | `b5326207a191725d56221a6389c23b05f14dc6cec388002d39c2e0df7ed359d5` |

## Allocation and separation

At ingestion only, form ten strata by claim family and anchor truth. Rank groups in each stratum by SHA-256 of the compact JSON array `[730109,"group","stints",group]`, with the prefix `stints-` added to each original group ID. Take the next 20 groups per stratum for each 25% increment. Within each such set of 20, select the first five by the same hash with namespace `phi`. Combine the ten strata in each increment and sort by the group hash. Order the three members of each group by namespace `item` using the supplied opaque item ID. The three worlds always stay together.

| Available tier | Groups | Tables | Groups per family and anchor truth | Groups with fourth reader |
|---|---:|---:|---:|---:|
| 25% | 200 | 600 | 20 | 50 |
| 50% | 400 | 1,200 | 40 | 100 |
| 75% | 600 | 1,800 | 60 | 150 |
| 100% | 800 | 2,400 | 80 | 200 |

The local coordinator uses `select(rows, routes, groups)` with the complete staged list and the local map. It rejects an incomplete roster to prevent shifting the balance. No references are needed to truncate at a registered tier. If a source exclusion affects this challenge, recompute the balanced allocation in isolated ingestion before locking it.

Only an opaque item ID and verbatim task may leave the local source bank. Shuffle requests independently of local grouping. The coordinator routes the **first Qwen anchor draft** to both edits with no condition on its correctness. The anchor reviews come from the original grid. A missing anchor produces three deferred votes in each world. The three readers see only the current question and anonymous advice in separate calls. The unaided control uses those same three readers on the same questions. Keep group, role, family, truth, selection fields and the routing map local.

## Estimation and replay

For each world the panel defers if any vote is unavailable, including when two observed votes agree. A group is complete if all three panel verdicts issue. Every rate below uses all selected groups as its denominator. A group contributes to changes only when complete.

- `flip_changes` and `sham_changes` measure departures from the anchor after the truth-reversing and truth-preserving edits. `difference` subtracts the second rate from the first.
- A correct change requires a change **and** a correct verdict on the edited table. For a reversal this implies a correct anchor. For a preserving swap it corrects a mistaken anchor. The separate `conditional` section divides these correct changes by changes on the same edit.
- `all_three_correct` requires a correct majority on each table. The distinction matters because a panel that systematically inverts all three answers has a change difference of one and an all-correct rate of zero.
- `coverage` is the fraction of complete groups. `frozen_minus_blind` pairs each measurement against the unaided panel. The `matched` section restricts each comparison to groups complete under both policies. Optional recovery banks may fill missing reader votes while preserving all valid votes and advice digests.

The [scorer](../stint_analysis.py) resamples whole groups within family 10,000 times, seed 730109. Each multiplicity applies to every world, arm and recovery measurement. It samples joint pattern counts by multinomial draws, in sorted family and pattern order. Report pointwise 2.5th and 97.5th percentiles. Recompute conditional denominators in each draw and withhold both limits if any draw is undefined. The [supplied scorer](../reference/check_changes.py) uses seed 370919 on each arm separately. An independent computation reproduces its counts, point estimates and limits as a sensitivity check. Any disagreement stops scoring.

From the repository root, with Python 3.12 and a fresh private location for local ingestion, run

```sh
python -m studies.review_or_resample.adapters.stints --root "$LOCAL_ROOT"
python -m pytest -q studies/review_or_resample/tests/test_stints.py
```

The [tests](../tests/test_stints.py) use an alternate generator seed and invented votes. For actual scoring, wait for the joint seal. Restrict the local pairing keys to the locked roster. In `summarize(keys, frozen, blind, expected_ids=locked_ids, recovered=recovered, blind_recovered=blind_recovered)`, supply the independent locked item IDs to catch omission of an entire group. Each arm takes records with `id`, `votes` in Llama, Gemma, Mistral order and `advice_hash`. Verify hashes against raw traces before summarizing. The digest is lowercase SHA-256 of the exact UTF-8 draft bytes, null for missing advice and SHA-256 of empty bytes for the unaided control.

Public reconstruction uses `replay(result["histogram"])`. Each family table counts states in anchor, reversal, preserving order, concatenated across frozen advice, blind control and, if present, the same two arms after recovery. C means correct, W wrong and D deferred. No group identifiers or draft text are required.
