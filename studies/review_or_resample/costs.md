# Deployment costs for review and resampling

[Policy calculator](policy_cost.py) · [Independent checks](tests/test_policy_cost.py) · [Decision protocol](reference/RUNBOOK.md)

The unit is **work per incoming question for one writer policy**, including questions that defer. A policy pays only for the chains it dispatches. The research bank acquires many more calls to observe alternatives. The cloud ledger separately covers all acquisition, calibration, startup, transfers, failed jobs and fixed costs.

## Inputs and units

The calculator consumes paired rows after the prediction seal and uses no reference labels. Verify the complete locked roster and trace integrity separately. Alongside the writer and reader verdicts, supply a `cost` object with exactly the corresponding array shapes.

| Key | Shape | Interpretation |
|---|---|---|
| `drafts` | 6 | One chain per writer slot |
| `reads`, `recovered` | 3 × 6 | Llama, Gemma and Mistral, in that order |
| `blind`, `blind_recovered` | 3 | Unaided calls for the same readers |
| `solo`, `solo_recovered` | scalar | Unaided Phi |
| `fourth`, `fourth_recovered` | 6 or null | Phi reviews on the prespecified group subset |

Each cost leaf contains nonnegative integers `calls`, `input`, `output`, `cached` and nonnegative finite `seconds`, `usd`. Every attempted chain has at least one call, even if its verdict is null. A missing writer draft has its own cost. All dependent review verdicts are null with six zero cost fields. For an unselected fourth reader, both cost arrays and both verdict arrays are null. Unaided chains are reused across writers during collection and charged in full to each standalone policy that requires them.

A recovered leaf includes the entire original chain. Keep successful natural verdicts and costs unchanged. If an exhausted call receives an extra constrained request, append its work even if the final verdict is still absent. A null recovery without another attempt must preserve the original null and cost. The technical audit must account for any unavailable recovery before scoring. Hypothetical fills of missing verdicts add no calls.

| Output | Meaning |
|---|---|
| `requests` | Dispatched chains, one per initial model request |
| `calls`, `retries`, `recovery_calls` | Executed attempts, attempts beyond the first, and the subset added by constrained recovery |
| `input`, `output`, `tokens` | Logical prompt tokens, generated tokens including terminal tokens, and their sum across attempts |
| `cached`, `uncached_input`, `cache_fraction` | Observed prefix hits, input less hits, and the ratio of aggregate cached to aggregate input tokens, null for zero input |
| `seconds` | Sum of chain times across all dispatched requests |
| `latency` | Estimated elapsed time, summing the longest chain in each successive stage |
| `usd` | Sum of the supplied amortized inference prices |

Latency assumes ready replicas and concurrent starts within a stage. A chain includes its own serial retry and recovery. Take the maximum **inside each assignment** before averaging. This assumption permits several simultaneous calls to the same writer. A serialized implementation can be compared with `seconds`. Neither includes an estimate of deployment queueing or cold starts. Preserve any batch-timing proxy and its provenance in the acquisition report. Measure actual batch throughput from completed work and elapsed batch time there. Prefix hits, chain timings and amortized prices reflect the recorded serving mix. Changing batching, cache residency or load may change all three. A replay price cannot establish an invoice or a guaranteed user latency.

## Decisions and stages

Average the 20 unordered starting triples uniformly. In `first3`, hold slots 1–3 fixed. Conditional on a starting triple, keep the same random order of the three unused positions in expectation. Draws with identical output remain distinct slots.

Most policies start with three concurrent writer chains. Any invalid start defers after that stage. On valid unanimity the split-triggered policies take the writer decision. On a valid split they incur the following additional work.

| Policy | Additional work on a split |
|---|---|
| `review` | Three parallel reviews, averaged over six one-to-one assignments |
| `sample6` | All three unused draws in parallel, including any that fail |
| `sample5` | Two unused draws in parallel, averaged over the three equally likely pairs |
| `stop5` | One unused draw. Buy the next draw only if the fourth was valid and tied the vote at 2–2 |
| `fresh_panel` | Three unaided readers in parallel |
| `one_expert`, `fresh_llama`, `fresh_gemma`, `fresh_mistral` | One unaided response from Phi or the specified reader |
| `writer3` | No further calls |

For `stop5`, a failed fourth ends the path. The fifth has its own sequential stage and can also fail. For fixed-size waves, a failed response never cancels its already dispatched peers. This distinction affects both work and elapsed time. If the split probability is $t$, `review`, `sample6` and `fresh_panel` each dispatch $3+3t$ expected chains. Retries, lengths, prices and latency can still differ.

**Placement controls.** `always_review` distributes on every valid triple. `shared_valid` requires three valid drafts and sends one uniformly chosen column to all readers. `iid_valid` also requires a valid triple but draws a slot independently for each reader, with replacement. Each costs six chains on a valid triple. Their expected additive work is identical there because each reader receives each slot with probability one third. Their elapsed times can differ.

`always_shared` is the cheaper standalone version. Pay for one randomly chosen writer chain, then three reviews only when that slot exists. Other slots need never be generated. `iid` pays for the three-draft bank and launches the three reviews only when every assigned slot exists. Unused invalid slots do not block this policy. With $k$ valid slots the probability of this launch is $(k/3)^3$. The calculator handles all 27 assignments when computing latency.

**Standalone controls.** `writer1` pays for one uniformly chosen slot from the starting triple. `slot1` through `slot6` charge their indicated slot alone. `panel_alone` pays for three concurrent unaided readers. `expert_alone`, `llama_alone`, `gemma_alone` and `mistral_alone` each pay one chain. Replacing a reader with Phi changes that position in both the advised and unaided panel. Preserve the original standalone model identities. The complementary-trigger diagnostic and the fixed-advice perturbations use extra research inputs and are excluded from deployment costs.

**Matched random review.** Fit the ratio of total split mass to valid mass within each corpus, writer and mode. Use zero if there are no valid starts. Mix the full costs of `writer3` and `always_review` at that rate. Refit it in every bootstrap draw before averaging writers or corpora. A pooled `matched_rate` describes the overall fraction of valid starts that trigger. The random policy still uses the separate fitted rates.

## Reading the aggregates

`run(rows, reps=10000, seed=730109)` returns JSON-compatible aggregates. For example, `by_task.tabfact.writers.qwen.all20.policies.review` contains the expected costs of split-triggered review. Use `equal_writers` to average the two writers. The four modes are `all20`, `first3`, `recovered` and `first3_recovered`. The writer bank and trigger never change in the paired recovery analysis.

- `conditional` reports subset mass and mean work on splits, valid triples, complete grids and fully observed cases. A zero mass gives null estimates. Split costs include the initial writer stage and retain the original random rate. A complete grid requires the applicable three or six drafts and their three readers. Fully observed cases also require all six writer votes, all three unaided panelists and Phi alone. Refit the rate when restricting to complete or fully observed cases. Pooled conditional costs divide the weighted numerator by the corresponding weighted exposure.
- `panels` compares the original panel and each single-reader replacement on the same selected groups. It provides point estimates for all 20 starts under both formats.
- `macro.five_task`, `macro.original_pair` and `macro.new_three` give equal weight to each constituent corpus. A macro is absent if any required corpus is missing. The synthetic study remains separate.
- `absolute` and `review_minus` give pointwise 95% percentile intervals for key policy costs in their native units. The array order is estimate, lower and upper. Positive differences mean review spends more. `recovered_minus_natural` uses matched draws. Resample entire source groups within each corpus, carrying both writers, assignments and all three synthetic worlds together. This uses the six-draw reference's group stream. The family-stratified synthetic edit analysis is separate. These intervals quantify source variation conditional on the recorded requests and prices.

After the gated join, `audit(rows, report)` independently enumerates the principal charges under both starting rules and formats. It compares requests, attempts, recovery calls, input, output, cache, summed service, elapsed time and dollars for nine policies in each writer and corpus. It returns counts and a maximum absolute difference, raising on disagreement. The test suite separately builds literal dispatch schedules for every policy and fourth-reader replacement, simulates all 729 ternary writer patterns in all 720 orders, checks matched-rate refitting and rejects corrupted fixtures.
