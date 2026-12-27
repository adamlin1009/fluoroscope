# Blinded table audit · coordinator guide

**Ready for an authorized offline collection. No one has been contacted. No human decisions have been collected.** These files support a reference-sensitivity check on the [earlier evaluation](../../draft_eval/assessment.md). The [design](design.md) fixes seed 730137, sample, ambiguity rubric, resolution rule and analysis. Do not give this guide to readers. Each workbook contains its own instructions.

| Original writer verdicts | Available tables | In each workbook | With incomplete reviews in sample |
|---|---:|---:|---:|
| Valid split | 165 | 165 | 9 |
| Valid unanimous | 1,533 | 165 | 6 |
| Missing | 2 | 0 | — |

The [issue receipt](receipt.json) records the form and map digests. Two cases happen to occupy the same position in both independently shuffled lists. The [separate static check](audit.json) reconstructed all 660 presentations and recovered their exact archived task hashes. It independently selected the same two ordered lists using only blind ballots and the public roster. Selection used no reviewer behavior or references. The check counted incomplete reviews after matching the sample.

## Private files

The package root is `artifacts/reviewer/review_value/human/` in the private workspace. Only the following standalone files are for readers, one per person.

| Stage | Reader file below the package root | Expected final return below the same root |
|---|---|---|
| Initial, independent | `first/workbook.html` | `returns/first.json` |
| Initial, independent | `second/workbook.html` | `returns/second.json` |
| Referrals only, if triggered | `third/workbook.html` | `returns/third.json` |

The third workbook is built only after both initial returns validate. Keep `coordinator/`, this repository, the parent directories and all other forms and returns inaccessible to readers. The coordinator must not rate cases. Protect the map, notes and identifiers as private records. Use separate local profiles or devices, an offline browser with JavaScript enabled and private download folders. Avoid browser synchronization, extensions and online spelling or translation services. The form uses no server or automatic storage. A checkpoint is a manual JSON download. Verify the download before closing the tab. An interrupted session without a checkpoint can lose work.

The [TabFact release](https://github.com/wenhuchen/Table-Fact-Checking/tree/2ab782ba42b5808076ac91fec846473aa5315a79) supplies the original content. Each workbook credits Wikipedia contributors and Chen et al. and preserves the pinned [repository notice](https://github.com/wenhuchen/Table-Fact-Checking/blob/2ab782ba42b5808076ac91fec846473aa5315a79/LICENSE). Keep the files private. The repository software notice alone does not settle redistribution rights for the underlying tables. Before any collection, arrange the applicable authorization, participant information, consent, compensation, access and data-retention terms. Keep personal or payment information separate. Do not publish prompts, notes or case-level mappings.

## Run the checks

Run Python 3.12 from the repository root. The private build uses the archived blind evaluation, its original scored prefix and the upstream license file. It neither downloads data nor calls a model. Preparation is idempotent and rejects changed files. The public template `workbook.html` contains no cases and cannot serve as a reader form.

```sh
P=artifacts/reviewer/draft_eval/venv/bin/python
"$P" -m studies.review_value.human prepare
"$P" -m studies.review_value.human check | diff -u studies/review_value/human/receipt.json -
"$P" -m studies.review_value.human.audit | diff -u studies/review_value/human/audit.json -
"$P" -m pytest -q studies/review_value/tests/test_human*.py
```

The tests use fabricated cases alone. The [browser check](../tests/test_human_browser.py) also needs local Playwright and Chromium. It skips if they are absent. With them installed, all 12 tests passed, including an offline export, a checkpoint round trip, a mismatched checkpoint, a literal HTML injection string, a 49-row by 20-column fixture and desktop and narrow layouts. The browser saw no study cases.

## Collection and blinding

1. Select two independent readers unfamiliar with the study outputs, plus a separate adjudicator if needed. Explain the workload of 330 decisions per initial reader, with breaks. Use the same written instructions. Do not disclose the strata, hypotheses, review results or other responses. Assign only one workbook to each person. Each workbook presents the caption, claim and entire table in original order. The interface adds a row number for citation. The form does not reveal IDs, model identities, votes, references or links. Someone deliberately looking up a public claim could still identify it.
2. Require a best YES or NO answer, a clarity code and an evidence note per case. No outside assistance, consultation or discussion. The rubric separates wording, table, missing evidence and other ambiguity from a clear reading. Save regular checkpoints. Only **Export final answers** produces a completed return. Preserve the original file as received. Copy its bytes to the corresponding return path. Do not edit JSON, fill gaps, reveal earlier answers or substitute cases. If a return fails validation, preserve it separately and resolve the issue with the same reader before locking. Document deviations.
3. Run the following only after receiving both final exports. This checks the form digest, position sequence, complete item count, binary decisions, codes and nonempty notes. It locks both raw returns and the referral list before creating the third form. These checks establish file consistency. They cannot authenticate an individual or establish independent work.

```sh
"$P" -m studies.review_value.human refer
```

4. If the referral count is positive, give the third reader only the new standalone file. Require a fresh reading. No initial votes, flags or notes accompany referrals. If the count is zero, skip the third return. All binary disagreements and any initial flag trigger referral. A clear third reading backed by at least one initial reader settles a referral. Preserve all others as unresolved.
5. After all required returns arrive, lock and recheck the dispositions. Record the returned SHA-256 digest in the research log before analysis. Only the last command reads the previously scored TabFact join. It first verifies the complete lock again and fails closed on missing or changed returns. No pilot or fresh keys are needed.

```sh
"$P" -m studies.review_value.human seal
"$P" -m studies.review_value.human verify
"$P" -m studies.review_value.human.score
```

## Reading the future report

The last command preserves `coordinator/sensitivity.json`. Report the two strata separately. For each, `first_by_second` gives binary counts. The `all` section includes agreement, flags, code frequencies, referrals, unresolved cases and the scoring summaries on every sampled case. The `resolved` and `clear_initial_agreement` sections have their own denominators. Empty subgroups yield null means.

- `differs` compares a reading to the published reference. `writer` and `review` measure correct issued decisions. `gain` subtracts writer majority from the uniform average over all six assignments. A deferral contributes zero correct mass. All measures are fractions.
- `low` and `high` use the smaller and larger per-case values over both possible labels for unresolved items. They coincide for fixed labels. These are ambiguity bounds. The paired gain bounds retain the same possible label for both policies.
- `valid_triples` weights by the two original stratum sizes. `sampling_se` captures only sampling controls from the finite population. The split census has zero sampling error for that population. The report cannot quantify reader effects, anchor a new benchmark or establish a causal effect of human uncertainty.
- `trigger_minus_writer_all_original_inputs` uses the 165 split cases divided by 1,700. The policy difference is exactly zero elsewhere. Its released-reference value should round to +0.961 percentage points. Investigate a mismatch before interpretation.

### Preparation record

On 27 December 2026 UTC the design was recorded at 04:42 before sample construction. An initial delimiter check failed because the archived rows use CRLF. The parser now checks every field through a row-delimiter normalization, and the separate audit reconstructs the original CRLF bytes. The sample and design did not change. The two private forms were built at 04:47. Only technical checks on fabricated cases exercised response collection, adjudication and scoring. There is no human evidence to report yet.
