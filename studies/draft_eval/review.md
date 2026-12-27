# What could overturn the draft-review findings?

[Pre-inference review](checks/assessment.md) · [Protocol](preregistration.md) · [Results](assessment.md) · [Reproduction guide](files.md)

**Scope.** The investigator supplied the scientific question, original design and reference implementation, authorized the adaptive amendment and set the compute limit. Lead Codex implemented and ran the study, reconciled objections and assembled the report. Separate Codex agents examined design, implementation, statistics, related work, interpretation and reproduction. Some worked on synthetic data before acquisition. Others had access to saved results. This is an internal computational audit. External peer review and independent data collection remain outstanding.

## Could we have measured a software failure?

**Sampling and source isolation.** The initial GPU image failed to import a pilot module. It produced no observations. A separate review identified the ordering of top-k and nucleus filtering as a potential mismatch. We checked the sampler, ran the [unlabeled bridge](bridge/README.md) and fixed the backend before any evaluation predictions. CUDA BF16 and MLX 8-bit yield different texts and some different verdicts. The bridge checks input fidelity and operating behavior. All reported evaluation results use the CUDA configuration. The [protocol](preregistration.md), [implementation](frozen.json) and [joint prediction receipt](predictions/joint.json) precede the local evaluation join in Git. Their hashes establish consistency with the recorded sequence. They cannot prove that no person ever viewed a reference.

**Two separate Mistral issues.** The local download of one completed reader job failed. All 47 Mistral blocks were already committed to the Volume. We [recovered the transfer](reporting/recover_transfer.py) without repeating a judgment. A second [transport check](reporting/attest_transport.py) matched the four worker receipts and [188 of 188 blocks](predictions/transport.json) against a fresh Volume read. Separately, the model sometimes broke the terminal verdict format.

| Mistral reading one natural draft | Requests |
|---|---:|
| Valid on first pass | 6,501 |
| Valid after the original layout repair | 1,563 |
| Valid after one format retry | 481 |
| Still invalid | 152 |
| Total | 8,697 |

The [blinded audit](predictions/format-audit.json) counted 71/5,098 failed natural Mistral reviews on TabFact and 81/3,599 on BoolQ. Across all original conditions there were also 118 failed unaided and 190 failed bare-advice requests from this model. The three other failures were Qwen writer calls. This distinction matters because the primary assignment comparison uses only the natural reviews and their writer drafts.

[An independent parser](reporting/inspect_failures.py) agreed with the original failure counts across conditions before the join. The later [syntax audit](results/mistral.json) used replies only. Of the 152 final failures, 101 retries embedded the marker in a line, 25 added trailing material, 18 had no marker, three placed it early and five had other syntax. Both attempts ended normally on all 152. Only 50 cases had a single matching marker on **both** attempts. A marker cannot establish a valid or correct decision. Our analysis retains every rejection. A change to the verdict channel would need a new comparison.

**Sensitivity to failures.** [All binary completions](results/independent.json) bound the possible natural assignment gain on these rosters well below one point. These are finite-sample bounds on missing binary votes. They say little about policies whose responses could change after a prompt or decoding redesign. The [matched-grid comparisons](report/tables/sensitivity.csv) weaken a claim that selective review beats full review on decision quality.

## Did the analysis count the right thing?

| Objection | Check and disposition |
|---|---|
| The six permutations could masquerade as six observations. | Each source contributes once. The [original reference](../drafts/reference/fluoroscope_drafts.py), [rational enumeration](audits/oracle.py) and [aggregate recount](report/recount.json) independently check weighting. Individual means are held fixed on a complete grid. Conditioning on delivery can change the comparison. |
| A missing vote could be dropped and the other assignments renormalized. | The [rehearsal](checks/rehearsal.json) tests incomplete inputs, corrupted order and interrupted workers. Missing required responses retain their mass as deferrals. The [separate implementation](reporting/independent.py) checked 207 fields per corpus from the private joined evaluation, including [extrema for incomplete grids](results/independent.json). |
| A fixed random trigger rate could understate uncertainty. | Refit the expected rate among valid triples in each of 5,000 paired group draws. Independent checks used the saved counts and a [second numerical calculation](reporting/numerical.py). The BoolQ random-control interval barely excludes zero. Another 5,000-draw bootstrap on the same observations has an estimated 42.9–46.5% chance of a nonpositive lower endpoint. This quantifies simulation variability on the fixed data. It cannot quantify how likely the policy is to fail in use. Retain the frozen intervals. |
| Nominally matching reviews could hide differences in work. | A [separate cost calculation](audits/cost_oracle.py) checks inclusion probabilities and the slowest parallel path. The [comparison table](report/tables/adaptive.csv) reports retries and tokens. Targeted review used more logical tokens on TabFact than the matched random policy. [Cloud charges](results/usage.json) cover data acquisition. No production deployment was timed or priced. |
| Misleading claims could survive a correct calculation. | A separate interpretation review challenged the role of repeated drafts, conditional accuracy and pointwise uncertainty. The report now pairs correct, incorrect and deferred decisions and separates evidence about questions from claims about models. |

## Attempts to falsify the interpretation

1. **Try a copier.** Copying each draft reproduces writer majority under distribution and a single writer draw under sharing. Even a positive assignment effect could follow mechanically. The [copy-adjusted intervals](report/tables/original.csv) include zero. On disputed complete tables, review nevertheless gained 16 expected correct decisions over the writer majority. Of those, 8⅔ came from questions with zero assignment effect. [Counts](report/tables/review_value.csv). This split describes the mechanism after observing reviews. It cannot be used as a free screening policy.
2. **Count wrong answers and referrals.** Deferrals account for most of the adaptive advantage over full review on tables and more than the net advantage on passages. The wrong-answer point estimates rise slightly in both comparisons. [All policies](report/tables/policies.csv). Operational noninferiority on correct mass does not imply lower harm.
3. **Check against a single call.** The previously selected Gemma alone had the highest point estimate of correct decisions per input on passages. On tables the adaptive rule adds calls compared with a single Qwen draft. There is no general recommendation to buy three drafts.
4. **Ask whether the bare-advice result is redundant.** The seven probabilities reweight a common set of potential responses. A separate reviewer checked the mathematical reduction. [Exact enumeration](reporting/algebra.py) verified 896 cases and reconstructed every reported point. The [contributions](report/tables/advice_types.csv) depend heavily on one model's opposite answers under the two prompts. This is a response pattern. It cannot establish a mental process, a general benefit of common advice, or how real-world errors are distributed.
5. **Check the novelty claim.** [Prior work](literature.md) already studies shared information, selection and conditional spending. The narrow contribution is measuring assignment and review value on the same recorded grids, with explicit controls for copying and missingness. Transfer to other panels, reliable verdict formats and independently adjudicated evidence remains open.

## Can a reader reproduce it?

A separate agent extracted only the two public study trees from [a681b81](https://github.com/adamlin1009/fluoroscope/commit/a681b811f558de8c9d487ea4ba1ae4b0ae0ce9b6). Two offline builds with cached dependencies, one after removing the distributed report, matched all 28 outputs and the [manifest](report/checksums.json) byte for byte. The pilot PDF and four PNGs matched too. A separate clean export reproduced the full-size synthetic receipt, 36 evaluation tests and the supplied matrix checks. These results apply to this software environment. They do not replicate inference on a new GPU. Replaying the private chain requires access to inputs and raw replies that are intentionally excluded from Git.
