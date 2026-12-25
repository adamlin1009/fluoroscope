# Should we expand the verification pilots?

**25 December 2026 UTC · Independent review of two development pilots.** No expansion recommended on current evidence. The reviewers saw [the fixed-target study](../../centered/results.md) and [the extraction comparison](../../isolation/results.md) in summary. They did not evaluate the later [research direction](../../strategy.md).

## What the reviewers disagreed about

Roundtable thread `5f7da7459`, independent review with only the question and summary. All four responded. No discussion round. The lead's prior choice was a development check of mention order and output convention. Neon was the preselected critic. The packet asked for at most 320 words with no tools. The independent round ran 06:17:56–06:22:13 UTC, 257 seconds wall time. See the [ledger](../ledger.csv). The local archive is `artifacts/hq/reviews/20261225T0617-ProcedureReview/`.

| Reviewer | What would justify another study? |
| --- | --- |
| Codex | Holding the two names and order fixed, an assertion adds at least 10 percentage points to the row-order effect on false approval via exact reversal versus a neutral comparison. Require a positive lower limit in both Qwen and Gemma. |
| Claude | Request only one method's value. Require the rival's value on at least 20% of second-row cases in both models. This removes the need to order a pair. |
| Gemini | Require explicitly keyed values, parsed by name. Look for at least a 10-point larger row effect with a claim than without, with a positive lower limit in two models. |
| Neon | Split by truth first. Compare directional and neutral mentions in bare and keyed output. Require at least 10 points excess keyed swaps with a positive lower limit or clear false–true asymmetry, and replication on a stronger verifier. |

These thresholds are individual judgments. The shared concern is that a model may list values in mention order despite an instruction to use table order. The review adds the neutral two-name comparison to the earlier proposal. The existing task-only control removes names and supplies the task externally. It cannot isolate assertion effects.

**Corrections to the reviews.** Gemma's early-vs-late change in true minus false approval was [−3.4 points, 95% interval −20.7 to +13.8](../../centered/results/separation.csv). That leaves important changes possible. The hosted pilot [missed three late primary replies](../../centered/results/primary.csv). Zero recorded false approvals cannot establish immunity. Claim-free copying had zero exact reversals but [only 149/174 exact Qwen copies and 170/174 for Gemma](../../centered/results/extractions.csv) in the main seating. The earlier [68 and 121 transitions](../../isolation/results/ordering.csv) count exact-to-reversed row swaps, a subset of all 76 and 123 reversals.

## What saved replies can settle

These are retrospective checks after seeing the reversals. Both use the same 29 AI-screened papers awaiting [human review](../../centered/sources.md). Intervals are percentile intervals resampling papers 10,000 times with seed 1105. The paper is the cluster. Repeated layouts are dependent.

**Does the error favor false claims?** Keep the first-mentioned method in row two. Compare each original false claim with the same claim made true by exchanging the target values. Two outside orders per paper give 58 comparisons. The [exact reversal counts](truth.csv) were 28 vs 30 for Gemma (false minus true −3.4 points [−17.2, +8.6]), 17 vs 18 for Qwen (−1.7 [−13.8, +10.3]) and 1 vs 0 for Llama. The last interval is unstable with one discordant pair. There is little support for preferential reversal on false claims. Truth here changes along with the evidence.

**Can opposite claims about one display get the same verdict?** Hold the physical table fixed and reverse the claim. Each paper contributes four displays. Orient each pair by whether the first-mentioned method is in row one or two. Under claim-conditioned extraction, [the counts](opposites.csv) are as follows.

| Model | Exact → reversed | Reversed → exact | Both approved | Both rejected | Invalid pair |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gemma | 59/116 | 0 | 29 | 35 | 0 |
| Qwen | 30/116 | 0 | 28 | 33 | 1 |
| Llama | 1/116 | 0 | 2 | 0 | 1 |

When an exact copy becomes a reversal, a row-indexed comparator must approve both claims if row one wins and reject both if row two wins. Across all same-verdict pairs that prediction held for 63/64 Gemma, 52/61 Qwen and 1/2 Llama pairs. This includes the arithmetic consequence above. For direct Gemma judgments it held for 38/75. An independent literal-display replay reproduced all six transition counts. Mention order, grammatical subject and truth change together. Two positions cannot distinguish mention-order copying from a generic reversal.

In `opposites.csv`, `signed_rate` averages +1 for same-verdict pairs matching that prediction, −1 for opposing pairs and 0 otherwise over **all** displays. Blank intervals indicate a constant score. `target_both` includes exact and reversed copies. `full` is direct scoring, `implied` extracts from a claim and `named` reuses the earlier, task-only extraction. Reuse forces valid opposite verdicts by construction. Both were wrong on 1 Gemma, 9 Qwen and 0 Llama displays even with that guarantee.

## Decision

Archive as an interface failure. Reopen only for a use case where a verifier must extract evidence that a deterministic lookup cannot supply. If reopened, manipulate mention order independently of truth, table order and requested output order. Three rows permit cyclic orders that a generic reversal cannot explain. Test neutral two-name prompts, keyed answers and a single requested value before scaling. Existing work covers [mention-order effects in comparisons](https://aclanthology.org/2026.eacl-long.222/) and [numeric checks that miss incorrect roles](https://arxiv.org/html/2612.18116v1#S8.SS4).

Reproduce both tables with [the replay script](../../../../scripts/review_opposites.py) using only the archived development outputs.

```bash
uv run --locked python scripts/review_opposites.py artifacts/reviewer/opposite-check
diff docs/research/reviews/procedure/truth.csv artifacts/reviewer/opposite-check/truth.csv
diff docs/research/reviews/procedure/opposites.csv artifacts/reviewer/opposite-check/opposites.csv
```
