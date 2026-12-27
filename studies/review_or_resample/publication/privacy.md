# Public release decision before scoring

An independent reviewer traced two ways a well-intentioned release could reveal private predictions. A reliability bin containing one record would publish its exact forecast and outcome. A sparse joint histogram of starting votes or paired edits could expose one source's response pattern if combined with other data. An ordered series of bootstrap means with public weights can also encode information about the underlying inputs.

## Implementation

[Disclosure](disclosure.py) runs the locked `estimate.compute` and `estimate.write_aggregates` unchanged. The **complete** reports, including both sets of ten calibration bins and the intervention histogram, stay in private storage with the unindexed joint frequencies. Their manifest is committed by digest. Withhold both histograms and all source-ordered replicate series, regardless of occupancy. The paired frequency replay is independently run in private. Publish denominators, occupied and singleton counts, empirical standard errors and intervals. The exploratory action comparison emits counts at each cutoff but no exact score or item index.

Two serializations change on the way to Git.

- Remove the joint state histogram in `swaps`. Retain paired and stratified estimates and separate audit results.
- For `routing`, show only one reliability partition per score, writer and task. For the four scores with rank bins, publish ten descending fractional deciles if there are at least 100 eligible inputs. For the remaining series, combine adjacent nonempty equal-width cells from low to high until each has at least ten input equivalents. Merge a final short tail backward. If the entire series has fewer than ten observations, omit it. Use only counts and indices to choose the partition. Retain mean predictions and outcomes weighted by counts. Do not publish the unmerged indices beyond the reported ranges. This is a reporting limitation on the registered reliability tables. All scalar diagnostics including ECE still use the originally specified inputs. Public ECE is rounded to three decimal places because its exact value with signed bias could reveal the residual of one isolated bin.

The export checks that only these two reports change. The floor governs reliability displays, not the source count of every secondary estimate. Rare-event counts, rates and small-budget summaries still carry residual linkage risk. The derivative provides neither a formal anonymity guarantee nor differential privacy. Never combine it with private identities, individual outcome tables, prompt text or per-example records.

## What can be verified without private material?

Run `python -m studies.review_or_resample.publication.checks` after the aggregate release. [This check](checks.py) reads no answers and requires only the Python standard library. It verifies the signed points, matching budgets, archived intervals and the exact empirical bootstrap standard error of X1.

- X1. For each writer and task recover expected correct counts in units of 1/120. Each input has 120 ordered starts. A tied writer continuation gets half credit on an even number of these starts. Average the differences over writers within task and then over five tasks. With $d_c$ the mean paired source difference as a fraction and $m_c$ the empirical second moment after averaging writers, the empirical source bootstrap SE in points is $20\sqrt{\sum_c (m_c-d_c^2)/n_c}$.
- V1. For each OLMo transfer task, verify each rule uses exactly a tenth of valid starts in expectation. Recover signed changes from corrections minus newly introduced errors and lost correct answers. Subtract the risk rule from the value rule and divide by **all** inputs. Take the mean over three tasks. Fractional votes and randomized boundaries remain fractional.
- Compare the primary interval triplets with the separate integer and quota audits. A reader cannot regenerate the actual bootstrap draws, verify model responses, check the label join or reconstruct the fitted quotas from these summaries alone. Those steps require authorized access to the archived material. The invented integration test exercises their code paths independently of this release.
