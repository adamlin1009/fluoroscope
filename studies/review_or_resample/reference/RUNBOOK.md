# Fluoroscope • When drafts disagree, who should get the next three calls?

This is a proposed follow-up for the existing Fluoroscope Codex session. Adopt it in a new study directory, preregister the choices below and run through reporting within the budget in the user's message. This package supplies candidate rosters, a generated challenge set, reference scoring and tests. Build the data adapters and Modal jobs in the checkout using the existing BF16 infrastructure.

## Decision and prediction

When three samples split 2–1, should we buy independent reviewers, buy three more draws from the writer, or simply stop? My primary prediction is that sending each of the three drafts to a different reviewer improves correct decisions per input compared with sampling three more times from the writer. The same first three drafts, trigger and nominal call count apply to both arms.

The [first evaluation](https://github.com/adamlin1009/fluoroscope/tree/a681b81/studies/draft_eval) found a 0.96 percentage point gain over writer majority on tables. Its passage result was uncertain. The old groups are development evidence. Do not put them into these estimates. The contribution to test is which kind of extra inference earns its cost and whether the particular draw matters after accounting for the question. Prior work includes [Adaptive-Consistency](https://aclanthology.org/2023.emnlp-main.761/) and [COMED](https://aclanthology.org/2026.aacl-long.278/). Check close concurrent papers before claiming novelty.

## 1. Freeze a new population

Read the latest study report, amendments, source exclusions, preflight checks and cost accounting. Preserve the two previous studies, all hashes and local work. Use a separate directory such as studies/review_or_resample. Never change the old runner's seal or open the old pilot labels. These are caps on fresh groups, before access, deduplication and context checks.

| Corpus ID | Target groups | Input and decision |
|---|---:|---|
| tabfact | 2,000 | Unused original table groups. Retain original claim, caption and full table. |
| boolq | 2,000 | Unused article groups. Retain the original full passage and question. |
| semtab | 800 | [SEM-TAB-FACTS](https://sites.google.com/view/sem-tab-facts), manual training annotations only. One claim per paper. Entailed = YES, refuted = NO. Retain multirow headers, spans, caption and notes. Exclude annotation and evidence tags. |
| scitail | 2,000 | [SciTail v1.1](https://ai2-public-datasets.s3.amazonaws.com/scitail/SciTailV1.1.zip), training only. Ask whether the premise entails the hypothesis. Neutral means NO to entailment. Cluster repeated premises or hypotheses and shared original questions when identifiable. |
| ruletaker | 2,000 | [RuleTaker](https://github.com/allenai/ruletaker), original synthetic D≤3 training theories. One question per theory, closed-world semantics. Preserve negative facts and rules. Hide answers, proof steps, depth and IDs. |
| stints | 800 | The supplied 2,400 synthetic items, three per group. Separate mechanism test. Exclude from the five-corpus primary. |

Verify source terms, download hashes, versions and label mappings, including that the selected RuleTaker resource has the stated semantics. Split labels at ingestion with an isolated adapter. Use only unlabeled text and IDs in selection. Group by source, normalized equality and near-duplicate components across studies. Check [prior overlap links](https://github.com/adamlin1009/fluoroscope/blob/a681b81/studies/drafts/source_links.json) as well as new overlaps. One source cannot cross pilot/evaluation boundaries. Audit rendering before sampling, with no truncation or gold information in prompts. Use task-appropriate question wording. Document benchmark exposure risk and report generated tasks separately from human-authored data.

The two CSVs contain IDs only, copied into a new ordered candidate list from the original 4,000-row reserve for each task. Verify every rank, ID and group locally. The scored prefixes occupy ranks 0–1699 and 0–1199 respectively. Exclude zero-based BoolQ ranks 3541 (linked to 995) and 2892 (linked to 1431). Verify that no later experiments have consumed these groups. Preserve the remaining order. For new sources rank groups and then items by SHA-256 of canonical IDs with seed 730109, with separate namespaces. Apply all eligibility rules before model predictions. Use all eligible groups if fewer than the cap. Do not backfill from a different benchmark. If an entire benchmark is unavailable, document that problem before freezing, continue with the others and withhold the five-corpus claim. Do not sample on model behavior.

## 2. Cross the writers and readers

Run the original Qwen3-8B and [OLMo 2 7B Instruct](https://huggingface.co/allenai/OLMo-2-1124-7B-Instruct) as two separate writers on the same items. Use the original Llama 3.1 8B, Gemma 2 9B and Mistral 7B reviewers. Add [Phi-4 14B](https://huggingface.co/microsoft/phi-4) as the fixed larger solo baseline. Pin exact weights, templates, stop tokens, output limits, parser and CUDA stack. Require the same evidence, a short reason and a final binary verdict. Keep native templates, BF16, no thinking mode for Qwen, and the previous temperature, top-p order and seeds policy. Never choose a replacement after seeing results.

For each question and writer, independently sample six anonymous drafts with distinct deterministic per-slot seeds. Keep all repeats. Each base reviewer sees every draft in isolation with the complete source. Also acquire one unaided verdict per base reader and Phi, reused across writers. Readers are greedy. Verify input hashes, stateless contexts, repeat behavior and invariance to slot order on technical fixtures. On a prespecified 25% subsample of source groups within each task, add Phi as a fourth draft reader. Evaluate all four possible three-reader panels on exactly that subset. Hold the original panel fixed for the primary. Report each replacement separately.

Use the original natural-format decisions, with the existing repair allowance, for the main result. A missing draft has no reviews. A policy that requires a missing verdict defers, even when two observed votes agree. Preserve assignment probabilities. Keep all failed chains. Report correct, incorrect and deferred decisions separately. A technical audit precedes scoring, particularly if more than 1% of grids are incomplete. Never silently recode malformed answers.

For a paired **format sensitivity** store a second reader verdict on each exhausted reader failure, including blind readers. Use the original question, same advice and frozen first-response text as context. Append a fixed neutral final-answer request, constrain to the valid token sequences for YES and NO, and log costs and token IDs. Do not feed the expected label. Leave the writer, original outcomes and trigger unchanged. Separately report fully observed grids, worst-case fills and this recovery policy. It measures recovery, not the effect of constraining every generation from scratch. Never attribute greater coverage alone to reasoning.

## 3. Run the decision comparisons

For each six-draft bank average over all 20 starting triples. A valid unanimous triple stops. A valid 2–1 split triggers intervention. An invalid triple defers. Report the first three fixed slots separately as the direct replication. On a trigger compare the following.

1. **Review.** Average over six assignments of the three drafts without replacement, one per reader. Keep each missing assignment's 1/6 probability mass.
2. **Sample six.** Use the three unused draws from this same writer. Vote across all six with exact half credit on a valid tie. The policy has the same three extra nominal calls as review.
3. **Stop at three matching votes.** Use the unused writer samples in random order until a verdict reaches three votes. Stop on required failure. At most five calls are needed. Also report the fixed five-draw version. With six complete binary draws these two rules and the fair six-vote policy have identical expected accuracy averaged over orderings. If the final count is 3–3, complementary orders cancel. Otherwise the winner already has a majority in any five. This makes early stopping an important cheaper comparison.
4. **Unaided panel.** Same three readers answer from source alone on splits. This estimates whether showing the drafts helps.
5. **Single expert.** Use one unaided Phi verdict on splits. Also report every single model, one random writer draft, three-writer majority, shared vs distributed review on all valid triples and the original rate-matched random policy. Recompute the random rate inside every resample. Run the original assignment contrast on complete grids. Report the full-denominator operational contrast separately.

**Same-question control.** For every valid six-draft bank, keep the decision on the original triple fixed but decide whether to review it using disagreement on its complementary three drafts. Still give reviewers the original drafts. Compare own-trigger and complementary-trigger accuracy, averaging all 20 starting triples. The trigger rate is then identical within each item. This diagnostic uses extra hidden samples and is not a deployment policy. Report the difference as the sum of the reviewer and writer terms from six_draw.py. An own-trigger benefit can reflect selection of unusually bad writer draws. It does not prove that disagreement changes reader competence. Report the rate of trigger switches and what remains on fully observed grids.

## 4. Test a frozen recommendation against changing evidence

Run stint_tables.py locally to regenerate tasks and local keys. Verify manifest hashes. Only task text and opaque IDs may go to inference workers. The generator uses synthetic racing tables with sum, fastest-stint, best-car, threshold-count and spread claims. Each group has one unchanged claim in three worlds. Two times swap in the same column between teams. One swap reverses truth and the other preserves it. Values, column distributions and claim text are held fixed within each group. Python and SQLite check every answer.

For the extra diagnostic, reuse the first Qwen draft from the anchor, unchanged, on the two edited worlds. Use the three original readers independently. The anchor responses are already in the grid. Never select the draft by correctness. Never show role, sibling task, group, expected answer or label-bearing metadata. Randomize order, isolate calls and keep only the anonymous advice. Verify its digest across all three worlds. Missing anchor means three deferrals in each world. A local scheduler can route using the pair map, without forwarding that map to workers.

Report the change in the majority verdict under the truth-reversing swap minus its change under the truth-preserving swap, coverage, all-three-correct rate and unaided-reader control. The latter two guard against inconsistent or systematically inverted answers. Distinguish the probability of changing from the probability of changing correctly. Resample whole groups within family. These are intentionally constructed perturbations. Their frequencies cannot estimate real-world prevalence.

## 5. Lock the analysis before any new evaluation generation

Use one primary endpoint. For each input compute the expected probability of a correct issued decision under review minus the same probability under sample six. A wrong decision and a deferral both receive zero for this endpoint. Also report both rates, coverage, conditional accuracy, average requests, tokens, cache utilization, retries, measured throughput, deployment latency assumptions and dollars. At the all-input level equal nominal call counts do not guarantee equal cost. Compute the cost of each deployed policy from only the calls it needs, including failures and excluding research-only enumeration. Show both the benefit against writer majority and the cost against early stopping.

Average the two writers equally within each source and then weight the five published task means equally. Report individual task × writer results, each writer's mean, the original Qwen pair and the three new published tasks separately. The synthetic challenge is excluded from this primary result. A positive lower 95% endpoint supports an average benefit on this suite. Require positive lower endpoints for both writer-specific means before describing cross-writer replication. Any claim about an individual task must identify its interval and whether it was exploratory. Prespecify the sign with no minimum effect claim. Report the original 0.5-point noninferiority analysis against always reviewing as a secondary result and also compare errors and deferrals. Do not carry the earlier one-point prediction into the new estimand.

Use 10,000 paired stratified source bootstrap resamples, seed 730109. Resample within each corpus and retain the two writers, all drafts, readers, alternate panels and permutations together. Keep the three synthetic worlds together. Report percentile intervals, precision of sparse contrasts, and a sensitivity to additional source links. Use pointwise secondary intervals and correct any family of claims you promote to confirmatory before scoring. The number of inputs, trigger counts and assignment counts are different quantities. Never describe 120 assignments as 120 independent questions.

Report the raw number of distinct sources having at least one split, the average trigger probability and realized design precision. For context, with a paired second moment of 0.35 on disputed inputs, detecting a five-point conditional gain at nominal 80% power and two-sided 5% requires roughly 1,100 independent disputes. This is an illustration, not a power guarantee. Use a blind design simulation on disjoint calibration fixtures to assess precision. Never resize on signed effects or cherry-pick split questions. If effects are sparse, say what the interval permits.

## 6. Execute in the existing checkout

1. Start with the prior [execution safeguards](https://github.com/adamlin1009/fluoroscope/blob/a681b81/studies/draft_eval/execution.md). Preserve the original anchors at commit a681b81 and check for later changes. Implement new model registries, task adapters, manifests, independent scalar recount, shard recovery, sensitivity analysis, cost accounting and reporting in a separate path. Do not mount a checkout in Modal or share labels, pairing metadata, credentials, raw local caches or analysis scripts. Do not publish raw third-party data.
2. Test with fabricated fixtures. Benchmark BF16 throughput, prompt fit, chat templates, terminal tokens, GPU memory and costs for every model on disjoint technical inputs. Use the existing L40S implementation if it fits. Check that the six seeds are exchangeable and that deterministic single-reader outputs can be reused. Select hardware and batch size only on technical feasibility and cost. Lock model revisions and disclose any necessary change before collecting research predictions.
3. Select the biggest affordable tier from 100%, 75%, 50% or 25% of each target with available data. Truncate ranked lists before inference, preserving the same relative targets, every corpus and both writers. Keep synthetic triples intact, select equal numbers from each family and anchor truth by a fixed hash within strata, and use 25% for the additional reader in every tier. Freeze the reduced roster before any outcome measurements. If even the smallest tier cannot fit, finish the harness and state what prevents execution. No automatic paid overrun.
4. At full scale the maximum under the stated targets is 11,200 inputs in 9,600 groups. The core requires 52 nominal requests per input (two writers × six drafts, three readers × twelve drafts, four unaided calls). The fourth reviewer on one quarter adds 33,600 calls. Frozen-advice edits add 4,800. Total 620,800 before retries, calibration, extra format checks or skipped invalid prompts. At the previous study's average evaluation cost the purely linear figure is about $12.76. This is not a quote. Measure the new mix, include startup, model downloads, CPU, GPU, memory, egress, volume storage, tails, checks and failed reservations, and leave headroom. Use prospective worker deadlines and dispatch limits. Reconcile billed usage separately from reservations without double counting.
5. Commit and hash the protocol, budget tier, tests, roster, model identities, environments and analysis implementation before main acquisition. Run all writer and review conditions on all locked inputs including unanimous ones. Use durable blocks with verified resume. Before opening evaluation keys, finish technical diagnostics without labels and seal every prediction bank, including control arms. Keep any corrupt or failed attempts and their costs. Do not regenerate for quality. A material protocol change requires a separate declared experiment.
6. Only then perform the local joins and score. Compare the production code against the supplied reference on complete, missing and tied inputs. Use an independently implemented recount on real joined data. Keep any deviations public. Deliver reproducible aggregate tables, a paper-ready report, independent audit notes, actual spend, exact replay commands, limitations and both failed and surviving predictions. Produce a forest plot of review versus sampling by task and writer, a cost versus correct-output plot, and a fixed-draft change plot with both intervention types. Keep the existing results visible. No new post hoc primary or promotional claims about novelty.

## Reference files and boundaries

The package supplies a local scoring reference and a challenge set. It does not contain a Modal launcher, third-party examples or a new model evaluation. Adapt the existing repo runner to acquire the inputs. Python 3.12 and NumPy are enough for these standalone checks.

```sh
python test_six.py
python test_changes.py
python stint_tables.py NEW_PRIVATE_DIRECTORY
```

Re-run the following only after sealing predictions and locally joining the references.

```sh
OPENBLAS_NUM_THREADS=1 python six_draw.py FROZEN_JOIN.jsonl > reference_scores.json
python check_changes.py NEW_PRIVATE_DIRECTORY/private_keys.jsonl FROZEN_TRIPLES.jsonl > edit_scores.json
```

For smaller tiers use a local keys file filtered to exactly the locked synthetic groups. The generator always produces the full set and its full manifest. Keep the keys local to the analysis environment. Never commit them or upload them to a worker. The task file is sorted by opaque ID, independent of variant order.

**six_draw.py** takes one row per input per writer. Use exactly qwen and olmo as writer keys. Corpus names match the table. Group IDs must be globally unique across tasks. For each writer, drafts is six raw writer verdicts, reads is a three-by-six matrix in Llama, Gemma, Mistral order, blind is their three unaided verdicts, and solo is the larger unaided Phi verdict. Values are YES = 1, NO = 0, unavailable = null. Example with invented values follows.

```json
{"id":"example42","group":"table42","corpus":"tabfact","writer":"qwen","drafts":[1,1,0,1,0,0],"reads":[[1,0,0,1,0,0],[1,1,1,1,0,1],[1,1,0,1,0,0]],"blind":[0,1,0],"solo":1,"label":1}
```

The reference covers the main decision contrast, random routing, early stopping and complementary-triple point estimates. Independently implement detailed cost, per-slot controls, alternate panels, paired sensitivity intervals, failure bounds and the supplementary analyses above. The runner must compare joined IDs to the locked manifests. The reference alone cannot detect a missing whole group.

**check_changes.py** takes one row per synthetic item containing id, votes (three reader verdicts, same order) and advice_hash (the SHA-256 of the exact anchor draft bytes, or null for missing advice). Use local raw-trace validation to ensure identical inputs except changed evidence. Run the same computation for the blind control using a fixed digest of an empty advice field.

**Verification performed here.** The policy check evaluated 144 invented grids against independent enumeration of all 720 draw orders and 12 decision rules. It includes all 64 complete binary writer patterns, 80 additional cases with missing-value tests, panel-copy and pairing checks. The generated challenge passed two arithmetic implementations, manifest equality, balance and four toy policies. A separate invented rehearsal passed with 22,400 writer-input rows, 9,600 source groups and 10,000 resamples. All timings and performance claims for the new models remain unmeasured.
