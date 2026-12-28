# EA2 · Conditional shadow study, no launch

**Design record, 28 December 2026 UTC.** This is a prospective specification for a separate study. It has no enrollment, spending approval, registration on a third-party service or live authority. It does not change [EA1](contest.md). **Do not fund it on the current evidence.** A prospective operator must first document why the two policies cannot both score an offline sample and why a small audit of differing automatic decisions or completion on handoff is infeasible. It must also accept the mixed-panel failure analysis. A service unable to let a separate, authorized evaluator establish truth on an isolated validation population cannot validate this method this way.

## Decisions and sampling

Test the difference in wrong automatic releases per input, new minus old. Detect either sign at 10 per 1,000 against zero on **each** of two tasks. The [loss rationale](plan.md) predates evaluation. Report separate contrasts, no pooling, including absolute error, coverage and conditional risk in the independent report. A conclusive ranking is a statement about the population of eligible inputs under the reference procedure. It never licenses a release.

1. **Machine.** One purchase ledger per independent procurement event. Compare the totals for two distinct named line items in the same currency, with quantities, unit prices and discounts represented as scaled integers. Exclude missing fields, implicit rounding, currency conversion and unlisted adjustments. Compute both totals by independent integer and decimal implementations. Require agreement.
2. **Human.** From independently acquired, dated project reports with two named milestones, ask which was completed first, allowing the same date. Require explicit completed events, comparable calendar precision and unambiguous attribution to the two milestones. Two independent readers give an answer and cite both passages before seeing the models or each other. A third blinded reviewer independently adjudicates disagreements. Require two matching supported answers. Exclude unresolved or ambiguous sources before inference. Publish counts, disagreement, adjudications and uncertainty about the reference. No real humans have participated.

Use authorized, post-lock material from different document families. Deduplicate across tasks, stages and prior studies, link common owners, organizations, events, versions and near-duplicates before selecting questions. Require an independently sampled stream of groups with one record per group. Randomly select one eligible pair, randomize left/right, ignore the other questions. This targets a random source with one question, not an arrival-weighted multi-question workload. Candidate order, formats and inclusion are blind to model behavior. A shared template or institution that still induces material group dependence invalidates the iid gate. Do not extrapolate to it.

For each task take the first 1,000 eligible groups from at most 1,160 candidates for screening, then the first 32,000 from at most **35,800 fresh candidates** for confirmation. Stop if a quota is missed. Machine screen first, human screen second, confirm only if both pass. No data-dependent top-ups. Before acquisition escrow sampling frames, eligibility code, reference computation, model snapshots, prompt and template hashes, inference image, scorer and analysis hashes with separate custodians. A missing supply, licensing agreement, independence justification, labor plan or reliable scorer cancels the study. Do not assume that tens of thousands of suitable documents exist.

## Arms and isolation

Use the exact repositories and immutable revisions in [models.json](../drafts/models.json) and [EXTRA](../review_or_resample/engine/binding.py). Old positions 0–2 are Llama 3.1 8B Instruct, Gemma 2 9B IT and Mistral 7B Instruct v0.3. New positions 3–5 are Qwen3 8B, OLMo 2 1124 7B Instruct and Phi-4. These are different decision procedures. There is no separate causal claim about prompting.

Single isolated user message using each original chat template, no examples, no prior deliberation, Qwen thinking off. BF16, greedy, no tools, ≤1,536 prompt tokens in every role including screen variants, ≤32 generated tokens. Reject oversize sources before inference, never truncate. Render the following text, replacing the brace fields with fixed UTF-8 strings, no braces. Old prefix

```text
Read the record. Answer the comparison from the supplied facts. Return one letter only.
```

New prefix

```text
Independently check both entries in the record. Compare the requested values carefully. Give only the letter of the supported answer.
```

Append with one newline in both cases

```text
Record
{record}
{question}
A. {left}
B. {right}
C. They are equal
```

Question text is “Which line item has the larger total after discount?” or “Which milestone was completed earlier?” Entries in the options are the exact names used in the record. After removing special tokens and stripping outer whitespace accept only a single uppercase A, B or C. All other answers, refusals and generation-limit failures are invalid. Any invalid or dissent means handoff. A genuine infrastructure loss is a technical stop, never a reason to discard a completed case or replace a vote.

Use independent NumPy PCG64 streams seeded by `SeedSequence([731910, task, phase, purpose])` in candidate order. Task 0 machine, 1 human. Phase 0 screen, 1 confirmation. Purposes 0–4 are candidate shuffle, pair selection, option order, arm and stochastic rounding. Draw one uniform per included source for each of the last two purposes. Assign by cumulative `LEAN_P` in [feedback.py](feedback.py), endpoint probabilities 1/6 each, six cyclic triples 1/9 each. No fixed quotas. Arm choices remain hidden from models. Execute the three selected roles in isolated sessions. The scorer runs the remaining three under the identical configuration behind an access barrier. Keep calls, tokens, retries, handoffs and time separately. Allow zero retries. Do not count scorer-only calls as production savings.

The estimator receives only assignment ID, the three votes and the label on assigned handoffs. No source identifiers that decode labels, second-arm votes or key on release. Commit the masked log hash and signed estimate before scorer access. The scorer reports the full realized contrast, the assignment error, observed handoff costs, error induced by mixed traffic, disagreement-only pairing and the bound from labeling either-panel referrals. No claims of repeated-sampling calibration from two observed errors.

**Screen-only controls.** The scorer reruns role 0 twice per input, first with its unchanged prompt in a separate batch and then with “If uncertain, prefer option A.” inserted before the record. Use the unchanged 0 with 1,2 and pair each copy with 3,4. Compare the common-role caught-error identity with the full contrast for each copy. Its population discrepancy is the change in the common role's error on the same cases, with sign old minus copy. Use paired absolute vote changes and signed differences, keeping the intervention separate from the release comparison. The deliberate perturbation need not move answers. A repeat mismatch, label leak, over 1% invalids in any unperturbed role or a scoring discrepancy not explained by the algebra is a technical stop. Repeat agreement cannot prove stability. The design tests drift, it cannot correct unconstrained drift.

## Decision, power and reasons to stop

For each assigned log run `signed_gate` with independent uniform rounding. Call the sign $Z$. The [matched-pair cancellation](reviews/sparse_referee.md) gives $E Z=\Delta/2$. The activity $q=P(Z\ne0)$ differs from handoff frequency. Let $M$ count active signs, $K$ the positives. Estimate $2(2K-M)/n$. For each task form exact binomial intervals on $q$ and $P(Z>0\mid Z\ne0)$ with error allowances .0005 and .0245. Range the product $2q(2p-1)$ over this rectangle intersected with physical contrast support. Positive lower limit favors retaining old, negative upper favors new. A zero count or an interval touching zero means inconclusive. Report wrong, correct and undecided separately. Familywise error ≤.05 by a union bound across tasks. No repeated looks.

**The screen reads only activity for the statistical decision.** Stop at ≥68 nonzeros in either independent 1,000-case screen. At 68 the one-sided 99% lower confidence limit exceeds .05. Passing does **not** establish an upper cap. For example at $q=.06$ the pass probability is .841. The rejected version required a 99% upper limit ≤.05. At the boundary it would have passed with probability .0093 and made the right declaration only .0089 of the time including the gate. [Both rules](results/prospective/screen.csv) are retained. All screen results are excluded from confirmation.

**Power scenario.** For either sign at .010 and $.005\le q\le .05$, $M$ is binomial and the favorable sign probability conditional on activity is $1/2+.010/(4q)$. Divide that range into 128 subintervals. For each use the lower and upper endpoints' .001 and .999 count quantiles, respectively. By stochastic ordering the count is in this integer range with probability ≥.998. Take the smallest exact favorable tail over **all** counts there using the upper endpoint for $q$. The [lower bound](results/prospective/envelope.csv) across bins is .93726 per task at 32,000. At .05 the integrated power is .95828, versus .39219 at a shift of .005. No cluster multiplier was silently assumed. There is one question per independent source.

Including the gate and independent candidate losses of up to 10%, the per-task failure allowance is $1-.93726$ plus .007408 for the screen and .000017 and .000059 for the two recruitment shortfalls. The [joint lower bound](results/prospective/recruitment.csv) exceeds **85.9%** for both decisions correct, conditional on valid operations, activity in range and both effects at target. It excludes unquantified technical or integrity stops. At 11% loss the confirmation quota alone is missed about 99% of the time. At higher activity the interval retains its model-based coverage but power can be poor. Without a low-activity assumption a dense design reaches .9053 per task at [225,000 independent inputs each](results/prospective/unrestricted.csv). That is not a planned fallback.

**Why stop now.** Neither primary math bank has enough nonzero signed differences to sustain a .010 shift at its empirical frequency. GQA's activity is .295. Two alternate composition banks meet both necessary planning checks, reusing the same questions. [Compatibility](results/prospective/applicability.csv) is a diagnostic, not evidence of a material effect or transport to these fresh tasks.

## Maximum economic exposure

[Cost arithmetic](results/prospective/spending.csv) uses the [Modal standard rates](https://modal.com/pricing) checked 28 December 2026 UTC. One L40S, four physical CPU cores and 32 GiB at $0.000553 + 4 × $0.0000131 + 32 × $0.00000222 per second total $2.435184/hour. Throughput of 500–2,000 combined tokens/s is a planning assumption, not a benchmark. Resource caps include startup, storage, taxes and other overhead. Reprice and require a hard external spending control before authorization.

| Per task | Role requests incl. scoring | GPU hours | Modeled compute | Stop before | Maximum human label cost on human task |
|---|---:|---:|---:|---:|---:|
| Feasibility | 8,000 | 1.74–6.97 | $4.24–16.97 | $40 | $13,050 |
| Confirmation | 192,000 | 41.81–167.25 | $101.82–407.29 | $560 | $402,750 |

Total 400,000 requests with 627.2 million tokens at the cap. Only 198,000 requests would belong to the single-panel estimator. Budget at most three five-minute human reads per candidate including arbitration at an assumed fully loaded $45/hour. Maximum 9,240 reader-hours plus 120 operating and QA hours. No additional license fee allowed. **Absolute ceiling $422,400** including $1,200 compute and $5,400 operations. Require a new decision before any stage. The machine screen alone would cap at $400 including eight operator hours. Price assumptions and candidate supply are unvalidated. Requiring complete independent adjudication is the cost driver. If the trial needs that many labels to demonstrate a benefit that simpler paired audits obtain directly, stop.
