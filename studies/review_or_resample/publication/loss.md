# How expensive is a deferral?

**Exploratory follow-up, 27 December 2026 UTC.** We had already seen the primary results and the pointwise comparisons, including advantages for Gemma and Phi. This document records the scope before calculating the additional joint band. It cannot restore prospective status. No new model outputs, policies, data, training or modifications to the original tests are involved.

Independent reviewers asked whether picking a promising single reader overstates the evidence, and whether the answer depends on counting every deferral as costly as an error. All four unaided single-reader alternatives were prespecified in [Decision 1](../estimands.md). Keep every starting triple, original trigger, natural failure, task and writer. When a valid start splits, compare the advised three-reader panel $P$ with one unaided $j$ from Llama, Gemma, Mistral and Phi.

## Signed loss reduction

Let a wrong decision cost one, a correct decision zero, and a deferral $\lambda \in [0,1]$. Express the improvement from switching to $j$ in units per 100 original inputs. With $W,C,D$ denoting wrong, correct and deferred proportions,

$$
G_j(\lambda)=100[W_P-W_j+\lambda(D_P-D_j)]
=(1-\lambda)100(W_P-W_j)+\lambda100(C_j-C_P).
$$

This follows immediately by substitution. It implies that the least favorable point over all these costs is the lower of the two endpoints. Costs of inference and latency stay separate. No deployment-specific loss function is assumed. A failure costing more than an error, costs that vary across cases, and resource penalties lie outside this calculation.

## Additional calculation

Independently enumerate all 120 ordered triples per writer and source. Preserve the unavailable mass of every assignment. Retain the two endpoints for each of the four fixed readers for the natural and constrained-reader channels on the five published tasks. Report Qwen and OLMo separately and their equal mean. This gives **48 endpoints**. The constrained channel changes the answer process and serves as a sensitivity check. It never supplies an initial writer verdict.

Reproduce all 48 signed point estimates and paired percentile intervals from the original policy totals with the same source resamples (seed 730109, 10,000 replicates). If they disagree by more than $10^{-8}$ points, resolve the discrepancy before interpretation. Use the 95th percentile of the replicate maximum absolute deviation from the point estimates across the 48 endpoints as one common half-width in points. Use NumPy's linear quantile convention. The endpoints share units. Common widths let the most variable comparisons determine resolution. Also report the same width on each successive quarter of the draws to expose simulation variation.

The band extends simultaneously over $\lambda$ by convexity. The maximum absolute deviation of any interpolated contrast cannot exceed the larger endpoint deviation. We describe an advantage as robust to the loss range within this screen only if both lower endpoints exceed zero. A negative result requires both upper endpoints below zero. Otherwise report the estimates and lack of resolution.

This is an approximate, conditional bootstrap sensitivity over source composition. Its family includes the four available single-reader alternatives, both channels, both writers and the pooled contrast. It does not correct the decision to examine this family after seeing results, other analyses in the report, or uncertainty across new serving runs, models, benchmarks or references. No confirmatory promotion or model selection follows.

Only aggregate deviations and summaries are released. The full reproduction needs the original scored release. The test suite can verify ordered enumeration against a separate start-then-assignment design on invented inputs. Public checks can reproduce endpoint arithmetic, interval matching and interpolation from posted aggregates.
