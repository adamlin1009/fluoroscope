# Human audit · coordinator's guide

**Blank forms only.** No one has been contacted. No data should go to a cloud annotation service. The workbooks are standalone offline HTML files for authorized private research use. The [first audit design](../review_value/human/design.md) and [second design](human.md) address different recorded experiments.

## Who gets which file

Open `~/Fluoroscope-annotation/give-separately/` on the research Mac. Files are on disk, outside Git. Send **individual files only**, privately. Keep this guide, all raw outputs, sampling records and the repository away from the readers. A and B can be completed independently. Prioritize B if resources are limited. Never treat whichever cases arrive first as the final sample.

| Person | Earlier TabFact, A | Main study, B |
|---|---|---|
| Reader 1 | `A1.html`, 330 | `B1.html`, 450 |
| Reader 2 | `A2.html`, 330 | `B2.html`, 450 |
| A different adjudicator | `A3.html` only if created | `B3.html` only if created |

Choose independent readers unfamiliar with the results and original answers. The same pair can handle both audits. The coordinator should not answer. Require separate devices or browser profiles and private downloads. Before distribution agree on consent, compensation, deletion and secure return arrangements, and check rights to show the third-party material to those readers. [TabFact and BoolQ](../review_or_resample/sources/reserve.md), [SEM-TAB-FACTS](../review_or_resample/sources/semtab.md), [SciTail](../review_or_resample/sources/scitail.md) and [RuleTaker](../review_or_resample/sources/ruletaker.md) have different notices. In particular, the Ai2 archives do not supply a blanket redistribution permission. Use restricted access and keep the files out of public repositories.

### Reader instructions to send with their file

> Open your file in a desktop browser offline with JavaScript enabled. Please work alone without internet searches, AI or discussion. Follow each decision rule and make your best binary choice. Mark unclear evidence or ambiguous wording separately. Cite the relevant row, cell, passage or rule and explain your answer. For numbered evidence, begin the note with a line number and space, such as “L3 The table gives …”. Do not put personal details in the file.
>
> Click Save checkpoint every 10–20 questions and before leaving. Verify the JSON file appeared. To resume, open the same HTML and use Resume from file. There is no automatic saving. Take breaks. When all items are complete, click Export final answers and return only the downloaded `final-….json` by the agreed private route. Tell the coordinator which workbook you completed. Please keep the last checkpoint until receipt is confirmed.

## After returns

At the repository root, set up a local shell helper. The locked Python 3.12 project is shared with the completed study.

```sh
run_human_audit() {
  uv run --locked --project studies/review_or_resample --python 3.12 \
    python -m studies.draft_visibility.handoff "$@"
}
run_human_audit prepare
```

1. Preserve each original download separately. Pass the real path in the command. The example paths below stand for those downloads. A checkpoint, wrong form, missing field, malformed record or conflicting replacement is rejected. Keep a rejected file separately and have the same reader complete the correct form. Never edit their answers. Keep names and contact details outside all returns.
2. Run this sequence for B. For A replace the letter **B** in the form codes and study argument with **A**. Each accepted return is stored once and protected by a digest. The program prints the number of referrals. If positive, send only the indicated third workbook for a new independent reading. Do not show earlier decisions or flags to the adjudicator.

```sh
run_human_audit receive B1 "/path/to/first-final.json"
run_human_audit receive B2 "/path/to/second-final.json"
run_human_audit refer B
# Only when referrals exist, after receiving the completed third workbook
run_human_audit receive B3 "/path/to/third-final.json"
run_human_audit seal B
run_human_audit verify B
```

3. Record the matching disposition digest in the research log before looking at scores. Only now run `run_human_audit analyze B`. For A run `run_human_audit analyze A` after its own seal. The private files are `artifacts/reviewer/draft_visibility/human/coordinator/analysis.json` and `artifacts/reviewer/review_value/human/coordinator/sensitivity.json`. Results must remain private until aggregate disclosure review. Validation can check integrity, not the identity, independence or quality of a human reader.

## Expected work

Planning assumptions in USD, with 20% sent to a third reader. Each first reader needs 16.5 hours on A at three minutes per question and 26.25 hours on B at 3.5 minutes. Allow four minutes per A referral and 4.5 per B referral.

| Audit | First two readers combined | Adjudicator | Coordination | Cost at $40/h reading, $75/h coordination |
|---|---:|---:|---:|---:|
| A only | 33 h | 4.40 h | 3 h | $1,721 |
| B only | 52.5 h | 6.75 h | 5 h | $2,745 |
| Both | 85.5 h | 11.15 h | 8 h | $4,466 |

These are estimates before recruitment costs, participant overhead and breaks. For both audits at 10–40% referrals, this gives $4,243–$4,912. Do not infer completion or independence from downloaded files alone. Budget variability in table complexity and reader speed matters.

## Verification and scope

The [receipt](results/workbooks.json) records full-form hashes, allocations and inclusion probabilities. An independent enumeration matched all 900 new presentations to their pre-inference stimulus digests. The first audit separately matched all 660. B includes 258 questions with at least one issued reversal, 92 with only issuance changes, and 100 representative controls sampled from unchanged splits and cases without a split. The task counts are 109 TabFact, 69 BoolQ, 78 scientific tables, 84 SciTail and 110 RuleTaker.

The population has one input per source. Use the recorded inverse inclusion probabilities and equal task weights, never the raw pooled sample. For the B reference correction the bound on the sampling standard error using the sum of squared per-case envelopes is 0.556 percentage points versus 1.131 under a simple random sample of 450. This **bound** concerns sampling only. It is neither observed uncertainty nor enough to resolve a change of 0.046 points. The worst-case checks are intentionally conservative. The historical reference is kept even after adjudication.

In B's report the archived totals are fractions. Reader estimates add weighted label corrections to these totals. `adjudicated.low` and `adjudicated.high` give ambiguity bounds for each metric, each with a finite-population standard error and a conservative marginal 95% Chebyshev interval. For a simultaneous outer confidence set for two unresolved extremes, use the two endpoints and a union adjustment (inflate each radius by √2). Refer to the [earlier guide](../review_value/human/README.md) for A. No referee has independently validated the underlying references yet.
