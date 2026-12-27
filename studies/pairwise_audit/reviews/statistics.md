# Statistical review before the new replay

27 December 2026 UTC. Independent design advice based on the assignment brief, supplied exploratory note, [registration](../../review_or_resample/preregistration.md), [estimands](../../review_or_resample/estimands.md), [cost rules](../../review_or_resample/costs.md) and public [draft visibility plans](../../draft_visibility/protocol.md), [switch plan](../../draft_visibility/switch_plan.md) and [earlier results](../../draft_visibility/switch.md). I did not inspect the private outcomes or calculate new archive estimates. The examples below are invented. This review does not make a reused bank prospective.

**Recommendation.** Keep the signed A minus B wrong-unanimity mass per 1,000 valid splits as the focal contrast. Use one additional error per 1,000 splits as a decision screen if an operator values one error at 100 manual reviews and regards an extra 100 reviews per 1,000 splits as consequential. The exchange rate alone does not determine the minimum worthwhile effect. A sign reversal in majority and selective performance is an algebraic necessity on complete binary grids with movement. The useful questions are how much it matters on the operational bank and whether the decision survives cheaper alternatives.

## What a service can infer

Let M be the probability of a correct issued majority, U the probability of three issued matching votes, W the probability of a wrong unanimity and r = W/U. Count both binary verdicts as automatic decisions. A service that only approves YES needs a separate endpoint. For all contrasts use Δ = A minus B.

- Divide each weighted split numerator by the same weighted valid-split mass. Average all 20 starts within writer and source, the two writers equally, and the five task means equally **before conditioning**. Retain sources without splits. At trigger rate t the split-stage wrong-approval mass per screened case is tW. Add the common mass of wrong unanimous writer stops only for a combined service. Combined conditional error requires adding the common writer coverage to the denominator too.
- A positive ΔW can come from covering more cases. When both rates exist, ΔW = mean(U) Δr + mean(r) ΔU, using the two-arm arithmetic means. Describe A as more accurate by majority and less reliable among automatic decisions only if ΔM and Δr are both positive. Reverse both signs for B. Require the same direction in ΔW for a corresponding claim about additional errors. Report issuance as well as correct yield.
- Independent thinning to q = min(U_A, U_B) after pooling gives matched wrong mass qr in either arm. Recompute q in resamples. This compares a random discard rule with no extra ranking information. At a coverage tie the minimum has a kink, so prefer Δr for inference and treat the matched mass as descriptive. Zero U leaves r undefined even when the matched mass is zero.

For one wrong acceptance worth one loss unit, incremental call cost k in those units, and total expected downstream loss c per referral, the split-stage loss is

    L(c) = W + c(1 − U) + k.

The downstream term includes residual adjudication errors if relevant. Do not also credit escalations as correct decisions. For a policy accepting any issued majority, replace W and U by wrong majority and issuance. A single issued answer has its own acceptance rule. The three initial writer calls are common sunk costs on splits. Include them for full-service totals. Token differences alone do not give k. The equal reader marginals match additive work on the frozen table, while cache behavior and queueing can change in service.

Compare each arm with referring every split at cost c. When U > 0 an arm can beat that baseline only if c > (W + k)/U. For a pair, the break-even value is (ΔW + Δk)/ΔU when ΔU is nonzero. Check the lower envelope of **all feasible actions** over c from 0.001 to 1. Identify any narrower action set explicitly. At equal coverage and cost the pair ranking is independent of c. An invariant panel can still lose to both alternatives.

**Two invented populations.** Among 1,000 splits, let nine have literal copying of a right writer majority. The remaining 991 panels always answer correctly. Then U = 0.994 for both, ΔM = 0.002, W_A = 0.001 and W_B = 0. At c = 0.01 and zero incremental cost, losses per 1,000 are 1.06 for A, 0.06 for B and 10 for referring all. Change 20 of the 991 constant panels to always wrong. The same contrasts now yield losses of 21.06 and 20.06. Referring all wins. Even the first example establishes a preference only within those three actions.

## Checks that can falsify an interpretation

1. **Keep failures visible.** Let C, E and F denote correct, erroneous and unavailable votes. An assignment issues only if all three are available. Every two-reader margin of the signed joint table vanishes. Summing over a missing coordinate and applying inclusion–exclusion gives

       Δissued = −ΔP(FFF)
       ΔM = −2ΔP(CCC) − Σ ΔP(CCF)
       ΔM − 2ΔW = −2ΔU − Σ ΔP(CCF).

   The sums run over the three positions of F. For example, the probability contrast of each CCE ordering equals minus the contrasts of CCC and the corresponding CCF. Swapping C and E gives the wrong-majority identity. Issuance can match exactly even while unanimity coverage differs.

   A useful test grid has rows FCC, ECC, ECC in slot order. Both policies issue on 2/3 of assignments. A and B give correct majorities on 2/3 and 5/9 respectively. Unanimity falls from 1/3 in B to 2/9 in A. Neither policy ever approves a wrong answer unanimously. Thus majority improvement at equal issuance can coexist with exactly unchanged conditional reliability.

2. **Bound the right quantity.** Project each cell to the binary indicator of an issued error. W is the product event. Even with failures its per-grid Δ is zero if any projected row is constant, otherwise ±1/9 or ±1/18 by the exceptional-slot argument. Filling every missing reader vote as correct reproduces operational W, so operational ΔW must lie in its binary-completion range. The analogous assertion for operational ΔM can fail. Hold original writer triggers fixed, share each fill across arms and overlapping starts and label independent-start extrema as outer bounds. Distinct endpoints may need incompatible fills. Keep recovery and sampling intervals separate.

   For completed A and B, common U can vary by fill. A sharp upper bound on the pooled Δr can be found by testing whether the sum over banks of the maximum weighted (ΔW − xU) across each bank's consistent fills is positive. This is equivalent to some positive-coverage completion having Δr > x. Bisect on [−1, 1]. Repeat for −ΔW and negate the resulting upper bound to obtain the lower bound. Flag zero-coverage possibilities. If every completion has zero coverage, the rate has no bounds to report. This method requires separable bank fills and does not apply when arms lack common coverage.

3. **Use the orientation as a control.** Freeze the original slot order. Swapping the two majority-verdict slots exchanges the B cycles. If every reader gives those two drafts the same outcome category, both cycles have the same joint output distribution even if readers use different verdict-only rules. A cycle gap therefore requires a within-verdict difference on the recorded grid. Call noise can create one. Exchangeable slot order can cancel signed cycle movement. Neither a null cycle mean nor a large absolute movement proves an advice mechanism. As a second check, independent draws equal the mixture (A + 2B)/3 for every event probability, before taking ratios.

4. **Probe reference sensitivity.** Reversing a source's reference sends its ΔW contribution to ΔU − ΔW and ΔM to Δissued − ΔM. Combine writers and starts before sorting weighted adverse changes. The fewest such flips needed to cross zero or the tolerance describe vulnerability to adversarial errors. They do not estimate label quality.

## Uncertainty and stopping

Resample 10,000 times within task, preserving linked sources, original source weights, both writers, starts, all controls and failure channels together. Recompute weighted denominators in each draw. Report undefined counts and withhold conditional intervals with undefined draws as in the original plan. Show triggered sources, positive and negative source contributions and largest influences. Sparse or degenerate bootstrap intervals cannot certify equivalence. Uncertainty concerns source composition conditional on the recorded calls and chosen tasks.

Use one paired two-sided 95% interval for signed ΔW. An interval wholly inside ±0.001 supports a small effect at this resolution, subject to adequate support. An interval extending through a boundary leaves materiality unresolved. For a stronger joint description in either direction, require the ΔW interval beyond that margin and the ΔM and Δr intervals wholly on the matching side of zero. Under valid marginal tails each false directional conjunction has at least one false component with at most 2.5% rejection probability. Allowing either direction costs at most 5% by the union bound. This argument does not protect a search over policies, subgroups or endpoints. Bootstrap tails are approximate and the replay is exploratory.

Keep secondary intervals pointwise. A simultaneous band for a fixed loss contrast over the entire cost range can use joint endpoint bounds and linear interpolation because the contrast is affine. For example, allocate the error budget across both endpoints and every pair claimed. Estimate crossings descriptively when ΔU is near zero. Do not turn a selected minimum into a claim of dominance.

Fund a fresh test only for a plausible decision at stake and a design able to resolve it. On fresh sources the cross-bank product must pair the same start, draft slots and endpoint before averaging, with independent reader banks conditional on those inputs and the same conditional mean in each bank. Shared service shocks can bias the product. Retain negative estimates, simulate zero true sensitivity with noisy calls, and treat repeatable squared movement and signed service impact as different questions.
