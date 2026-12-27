# When three reviewers read the same draft

**Pilot feasibility report · v2 · 384 groups · local inference only**

The two evaluation rosters have been fixed for review. No main-set generation has run. The only pilot labels used after intake selected **Gemma** from the three unaided readers. No pilot accuracy difference, directional comparison or advice-accuracy simulation was computed.

## What could change?

Each case has three stochastic Qwen drafts and three readers. Sharing averages the three same-column panels. Distribution averages the six one-to-one assignments. Every reader encounters every draft equally often in these averages. A change in expected majority agreement can only come from the way votes co-occur. The underlying table or passage remains available to every reader.

| Feasibility metric | TabFact | BoolQ |
| --- | ---: | ---: |
| Eligible source groups | 8,152 | 6,572 |
| Pilot groups | 192 | 192 |
| Complete writer triples | 192 | 192 |
| Any identical text / all identical | 136 / 57 | 157 / 79 |
| Writer verdicts disagree | 20 | 5 |
| Complete 3 × 3 grids | 188 | 183 |
| Any layout correction / model retry | 42 / 22 | 85 / 17 |
| No corrections or retries | 130 | 91 |
| Nonzero shift among those untouched | 12 | 0 |
| Nonzero shift among grids with a retry | 4 | 0 |
| Changing readers, 0 / 1 / 2 / 3 | 138 / 30 / 15 / 5 | 163 / 20 / 0 / 0 |
| At least two readers change | 20 | 0 |
| Exactly two, aligned / opposed | 13 / 2 | 0 / 0 |
| Stable reader, Llama / Gemma / Mistral | 8 / 6 / 1 | 0 / 0 / 0 |
| Can change the probability of a majority | 18 | 0 |
| Absolute change, 1/6 / 1/3 | 3 / 15 | 0 / 0 |
| Conservative pilot ceiling (pp) | 3.385 | 0.174 |
| Missing-vote completion width (pp) | 0.521 | 0.174 |
| Complete six-cell advice sets | 183 | 174 |
| At least two respond to verdict-only advice | 58 | 11 |
| Invalid unaided calls out of 576 | 8 | 9 |

Exact text comparisons include punctuation and case after outer whitespace removal and any recorded repair. Writer summaries require three valid drafts. Correction counts use the three writers and nine natural reviews in each complete grid. Both correction types can occur on the same grid. Untouched grids may represent easier cases. Responsiveness requires the corresponding complete grid. A reader changes if its verdict differs across slots. For exactly two varying readers, alignment means positive covariance across the three slots. The stable reader counts are in fixed roster order. The controlled check compares each reader's responses to bare NO and YES advice, regardless of natural draft agreement.

TabFact has 18 potentially consequential grids out of 188 complete ones. Reaching one point here would require at least 29.5% of the conservative ceiling after gains and losses cancel. BoolQ has 0 potentially consequential grids out of 183 complete ones. A full point is arithmetically impossible on these particular pilot grids, even allowing either sign on each item and the most favorable binary completions.

These are feasibility statements about the sampled votes. An absolute ceiling is the average magnitude of the paired changes, with the largest feasible magnitude used at any incomplete grid. It neither establishes a gain nor bounds performance on new cases. Agreement between a majority and the reference could improve or deteriorate. Even identical drafts contribute to the denominator.

The additional missing-vote width is the difference between the largest and smallest attainable contrast over all binary fills, holding observed cells and unknown reference labels fixed. Exchanging reference directions leaves each item's width unchanged. This exploratory quantity measures potential sensitivity to missing votes on the pilot alone. It does not quantify uncertainty from sampling new cases.

**[48-case review](tiny.diagnosis.json)** — All 16 non-deliveries were from Mistral. Six were natural reviews spanning four groups. Six were unaided and four involved bare advice. Tokenizer hashes, message IDs, full source contexts, retries from the first response only, token stops, raw decoding and the strict final line parser all verified. Each call stopped normally twice. For the six natural failures, the initial responses had three missing markers, two unanchored terminal markers and one multiple-marker response. The retries produced five nonconforming final lines and one missing marker. A further layout correction after a model retry would exceed the frozen budget. These are protocol-defined response failures. Retain every case unchanged and collect the rest of pilot-1 only. Each task has two of 24 affected groups. Decisions to defer could depend on the task, draft and latent correctness. Report complete-grid denominators, deferrals and worst-case completions. Do not extrapolate the complete-grid estimand to every source without a missingness analysis.

**[384-case review](rest.diagnosis.json)** — All 70 invalid calls were Mistral responses. The 26 missing natural reviews affected four TabFact and nine BoolQ groups. Another 17 unaided calls and 27 verdict-only calls were invalid. Both attempts in every failed call reached normal stop tokens. Reconstructed message IDs matched the recorded hashes, source contexts were complete and token decodes matched. For natural failures the final retry had 19 nonconforming final lines, six missing markers and one marker before the final line. All exhausted their allowed retry. Accept the resulting deferrals under the existing rule. The rate of incomplete grids differs across tasks. Excluding difficult responses could change the mix of cases. Report the realized complete counts and missing-vote bounds. Apply the existing rule that an invalid unaided response is wrong for reader selection. Preserve the gap between planned and usable cases. No additional retries.

## Where the two policies can differ

This exploratory check was added after the unsigned plans were recorded. It never reads reference labels. A grid can shift if the chance of a YES majority differs between the two assignments, regardless of which answer is correct.

| Corpus | Writer outputs | Complete / total | 2+ change | Can shift | 2+ switch on bare advice / valid |
| --- | ---: | ---: | ---: | ---: | ---: |
| TabFact | All draft texts identical | 57 / 57 | 0 | 0 | 11 / 53 |
| TabFact | Varied text, one verdict | 112 / 115 | 4 | 4 | 39 / 111 |
| TabFact | Draft verdicts disagree | 19 / 20 | 16 | 14 | 8 / 19 |
| BoolQ | All draft texts identical | 77 / 79 | 0 | 0 | 5 / 71 |
| BoolQ | Varied text, one verdict | 101 / 108 | 0 | 0 | 6 / 99 |
| BoolQ | Draft verdicts disagree | 5 / 5 | 0 | 0 | 0 / 4 |

Within the same item and reader, 0 of 1,695 duplicate-text comparisons produced different greedy token sequences. These comparisons overlap. They check execution consistency. The source group remains the sampling unit. Two or more changing readers are necessary for any shift. Even when writers agree, different explanations can accompany different votes. These associations can also reflect underlying task difficulty. The bare-advice counts use a separate denominator and do not establish an improvement under misinformation.

### A rare-event sensitivity check

| Corpus | Complete | 95% cap | Any completion | 95% cap |
| --- | ---: | ---: | ---: | ---: |
| TabFact | 18 / 188 | 4.622 pp | 21 / 192 | 5.122 pp |
| BoolQ | 0 / 183 | 0.541 pp | 1 / 192 | 0.816 pp |

Under an independent, identically distributed group model, let q be the probability that a group's majority probability can change. The absolute expected accuracy difference is at most q/3 because the maximum item-level shift is 1/3. The complete-case column uses only observed complete grids. The final column treats a partially observed group as potentially movable whenever **any** completion allows a change. This counts an observable superset of the changes possible under a particular binary fill. It does not model the operational costs of abstention.

Each pointwise cap is 100/3 times the one-sided 95% Clopper–Pearson upper bound for q. The supplied calculation and an independent beta quantile agree. This is an exploratory sensitivity analysis conditional on the sampling model, separate from the exact pilot arithmetic and the prespecified normal-approximation size. Correlated sources, a changed distribution or a different output format can invalidate an extrapolation. No direction or replication is established. See [the counts](opportunity.csv) and [calculation](opportunity.json).

## A proposed evaluation, still sealed

| Corpus | Upper moment | Raw n | Rounded with floor | Fresh n | Detectable pp | At pilot completeness | Nominal calls | Device hours |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TabFact | 0.020665 | 1621.9 | 1,700 | 1,700 | 0.977 | 0.987 pp (1,664) | 37,400 | 13.47 |
| BoolQ | 0.010393 | 815.7 | 1,200 | 1,200 | 0.824 | 0.845 pp (1,143) | 26,400 | 6.43 |

The locked calculation uses the largest squared paired change over completions at each group. It adds a one-sided Hoeffding allowance of √(log(20)/(2m))/9 to the mean and caps the result at 1/9. Multiply that upper moment by (z(0.975) + z(0.80))² / 0.01² to size for 80% nominal power at two-sided 5%. Round up by hundreds, with a floor of 1,200 and a cap of 4,000 per task. The cap binds for neither corpus. The last precision column rounds retained groups down at the pilot's completeness rate. This is approximate planning under independent group sampling. Correlated sources, rare changes, distribution shifts and selective missingness can make the approximation unreliable.

The [original planner](../../reference/fluoroscope_drafts.py) and an [independent algebraic recount](../../design.py) agree. The [size receipt](sizes.json) predates the unaided selection. The [proposed lock](manifest.json) points to separate [TabFact](tabfact.proposed.jsonl) and [BoolQ](boolq.proposed.jsonl) manifests. Together they contain 2,900 fresh groups. Selection used equal weights for the two corpora, invalid votes counted as errors and roster-order tie breaking. Any reported agreement for the selected reader on the same pilot would be optimistic.

## What the Mac measured

| Stage | Base calls | Retries | Layout fixes | Invalid | Input tokens | Generated | Output tok/s | s / case | Peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| TabFact · Qwen | 576 | 1 | 23 | 0 | 365,179 | 14,624 | 11.0 | 6.91 | 8.72 |
| TabFact · Llama | 1152 | 1 | 0 | 0 | 714,857 | 23,803 | 26.2 | 4.73 | 11.09 |
| TabFact · Gemma | 1152 | 0 | 0 | 0 | 739,195 | 23,813 | 19.6 | 6.33 | 18.18 |
| TabFact · Mistral | 1152 | 115 | 138 | 22 | 843,901 | 27,245 | 22.5 | 6.30 | 10.89 |
| TabFact · Pooled | 192 | 0 | 0 | 0 | 136,588 | 4,021 | 4.9 | 4.26 | 10.31 |
| BoolQ · Qwen | 576 | 0 | 49 | 0 | 127,050 | 11,199 | 12.7 | 4.59 | 8.72 |
| BoolQ · Llama | 1152 | 2 | 0 | 0 | 304,097 | 20,441 | 31.7 | 3.36 | 11.09 |
| BoolQ · Gemma | 1152 | 0 | 0 | 0 | 277,337 | 20,289 | 25.2 | 4.19 | 18.18 |
| BoolQ · Mistral | 1152 | 164 | 522 | 48 | 326,025 | 22,795 | 25.6 | 4.63 | 10.89 |
| BoolQ · Pooled | 192 | 0 | 0 | 0 | 56,785 | 3,403 | 7.0 | 2.53 | 10.31 |

| Corpus | First 24, s | Next 168, s | All, s | Median, s | 95th pct, s |
| --- | ---: | ---: | ---: | ---: | ---: |
| TabFact | 28.48 | 28.53 | 28.53 | 26.43 | 43.72 |
| BoolQ | 19.57 | 19.26 | 19.30 | 19.00 | 23.84 |

The collection used 8,448 first attempts out of 8,448 nominal pilot calls, 283 model retries and 732 deterministic layout edits. The latter consume no extra model calls. 70 attempted calls ended invalid, and 0 calls were skipped. 44 additional repeat requests and 2 repeat retries matched the original token IDs exactly. Total retained-run model executions including repeats were **8,777**.

Measured, excluding repeats, there were 3,891,014 logical input tokens, 1,274,254 input tokens after prompt-prefix reuse, and 171,633 generated tokens including stop tokens. Another 30,378 greedy batch slots were padding after a row finished. Generation batches took 2.55 device-hours, averaging 0.95 model attempts/s and 18.7 generated tokens/s. The model loops with repeats, per-case checks, loading and weight verification took 2.60 hours. This excludes process startup, fixture runs, the retired check, conversion and pauses. An AC interruption in the first 48 cases is counted through the last saved record, and resumed model loads count toward the measured total. Peak Metal allocation reached 18.18 GiB. System-wide swapouts changed by 0 pages during the recorded model loops.

**Projection for the proposed rosters.** 63,800 nominal calls, about 65,873 attempts at pilot retry and skip rates and 32.93 million logical input plus output tokens. At the same serial model schedule, estimate 19.90 device-hours from all retained cases or 19.90 from ranks after the short check. Applying the observed model-loop overhead fraction gives 20.15 hours. The latter scales even fixed overhead, so it is a scheduling scenario. These use the same pinned weights, caches and machine, with no allowance for charging interruptions, other workloads or unexpected failures.

## Accounting for each workflow

### TabFact

| Workflow | Nominal | Calls¹ | Model retries | Layout fixes | Input | Output | Trace s | Trace cases/min | Deferred |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Copy one draft | 1 | 1.002 | 0.002 | 0.040 | 634.0 | 25.4 | 3.45 | 17.37 | 0.00% |
| Selected reader, unaided | 1 | 1.000 | 0.000 | 0.000 | 624.5 | 20.9 | 6.07 | 9.88 | 0.00% |
| Unaided majority | 3 | 3.141 | 0.141 | 0.156 | 1945.8 | 69.0 | 15.58 | 3.85 | 4.17% |
| Writer majority | 3 | 3.005 | 0.005 | 0.120 | 1902.0 | 76.2 | 6.91 | 8.69 | 0.00% |
| One draft, three readers | 4 | 4.075 | 0.075 | 0.139 | 2661.1 | 87.6 | 18.53 | 3.24 | 0.87% |
| Three drafts, selected reader | 4 | 4.005 | 0.005 | 0.120 | 2613.4 | 97.1 | 11.16 | 5.37 | 0.00% |
| Three drafts, three readers | 6 | 6.078 | 0.078 | 0.219 | 3929.1 | 138.4 | 21.98 | 2.73 | 0.87% |
| Three slots with replacement | 6 | 6.078 | 0.078 | 0.219 | 3929.1 | 138.4 | 21.98 | 2.73 | 0.87% |
| One random reader, three separate calls | 6 | 6.078 | 0.078 | 0.219 | 3929.1 | 138.4 | 12.13 | 4.95 | 0.69% |
| Both advice cells per reader | 6 | 6.245 | 0.245 | 0.266 | 3941.3 | 134.1 | 16.13 | 3.72 | 4.69% |

### BoolQ

| Workflow | Nominal | Calls¹ | Model retries | Layout fixes | Input | Output | Trace s | Trace cases/min | Deferred |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Copy one draft | 1 | 1.000 | 0.000 | 0.085 | 220.6 | 19.4 | 1.94 | 30.85 | 0.00% |
| Selected reader, unaided | 1 | 1.000 | 0.000 | 0.000 | 226.5 | 17.7 | 4.05 | 14.81 | 0.00% |
| Unaided majority | 3 | 3.203 | 0.203 | 0.724 | 748.7 | 59.3 | 10.74 | 5.59 | 4.69% |
| Writer majority | 3 | 3.000 | 0.000 | 0.255 | 661.7 | 58.3 | 4.59 | 13.07 | 0.00% |
| One draft, three readers | 4 | 4.104 | 0.104 | 0.378 | 1031.3 | 72.3 | 12.23 | 4.91 | 3.65% |
| Three drafts, selected reader | 4 | 4.000 | 0.000 | 0.255 | 957.5 | 76.1 | 7.12 | 8.43 | 0.00% |
| Three drafts, three readers | 6 | 6.104 | 0.104 | 0.549 | 1472.5 | 111.2 | 14.87 | 4.03 | 3.65% |
| Three slots with replacement | 6 | 6.104 | 0.104 | 0.549 | 1472.5 | 111.2 | 14.87 | 4.03 | 3.65% |
| One random reader, three separate calls | 6 | 6.104 | 0.104 | 0.549 | 1472.5 | 111.2 | 8.16 | 7.35 | 1.56% |
| Both advice cells per reader | 6 | 6.349 | 0.349 | 1.115 | 1545.4 | 113.0 | 11.06 | 5.43 | 9.38% |

¹ Averages over uniform policy assignments and all cases. Calls include actual retries and exclude skipped calls. Input and output columns are logical token counts per item, including retries. The replacement comparison draws from a precomputed three-draft bank. The one-reader control averages the three possible readers. The advice row covers collection of the six experimental cells. Any unavailable required response causes deferral.

The **trace** columns reconstruct elapsed time for selected calls. Count one measured shared prefill per selected model, add serial writer and retry time and the latest selected stop within each parallel reader batch, then sum models. Other rows were still present in those batches. Standalone policy latency and throughput have not been benchmarked. Only the collection-stage timings above are direct measurements. Four calls do not imply equal latency, token volume or price.

## Boundaries and audit

The [retired v1 check](../v1/quarantine.json) involved 48 separate cases, 1,173 model executions including repeats and 20.27 active minutes. Incomplete grids (TabFact / BoolQ) were 0 / 9. Those groups and their whole pilot block remain quarantined. [Archived code](../../frozen/v1.code.zip) and the original receipts remain available.

- [Direct enumeration](independent.json) checks the magnitude and frequency of changes against a second implementation. The [anonymous counts](anonymous_counts.json) preserve these unsigned quantities across every completion. The public checker recalculates them without identities or reference labels. [Environment and stage records](environment.json) identify the execution platform and libraries.
- [Source eligibility](../../intake.json), [model revisions](../../models.json), [weight hashes](../../checksums), [input budgets](../../context.json) and [protocol](../../protocol.md) describe the sample and limits. Training-pool overlap with model pretraining is possible. Near-duplicate grouping and title matching can leave unobserved dependence. The [all-pairs audit](../../source_check.json) refers to the full banks. The proposed manifests contain these counts of flagged pairs under the alternative overlap denominator — TabFact 1, BoolQ 0. The proposed lock carries their group IDs for a later cluster sensitivity check.
- A controlled finding about advice reuse would leave open the effects of independently collected evidence, different model families, free-form discussion, larger panels and other tasks. The [technical log](../../log.md) includes failures, AI assistance and decisions.
- The [case timings](timing.csv), [workflows](workflows.csv), [aggregate measurements](technical.json) and [stage records](stages.csv) are derived from preserved, checksummed private outputs. Per-call traces and vote matrices stay local. The [pilot-only replay](../../README.md) requires no reference files or generation. The [public check](../../public_review.py) verifies the published arithmetic and reproduces the figures from aggregates.
- The proposed evaluation roster lock was recorded at 2026-12-27T03:01:59.245717+00:00. Selection opened at 2026-12-27T03:02:08.578292+00:00. The pre-inference seal is `c0d814b9bcac922bfec296c639d45ec5faaa2ff3a3ec6489d3c16909efada8b2`. This is a local commitment. A later full experiment requires a separate decision.
