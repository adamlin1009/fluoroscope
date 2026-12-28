# EA1 · What does it cost to learn from live releases?

**Exploratory after the locked replay.** All operational comparisons here are counterfactuals on the same archived answers. No live decisions, purchased labels or model calls. A role's vote must be stable across assignments and reveal order. The explicit reference is indispensable. Higher accuracy conditional on release can coexist with more errors per input if coverage rises.

## Two different safety requirements

**1. Do no worse than the incumbent for every population.** Under unrestricted joint laws every automatic transcript must establish all three incumbent votes and issue their agreed answer. Otherwise an unseen incumbent vote can prevent its release, or the incumbent's different answer can be correct. Put all probability on that completion and choose a key making the new action wrong. The old policy makes zero wrong releases there. No randomization of the other actions can offset even a small chance of that error.

With three calls, no forced review and mandatory release on valid unanimity, only the incumbent can authorize automatic decisions in this strong sense. If the first two old votes differ, the unused call can query another role without changing that handoff. This does not identify the replacement on populations with unanimous old votes. To identify the replacement one must relax something. This is a statement about worst-case protection of wrong releases per input. It makes no claim about a particular vetted challenger, conditional accuracy, or net utility.

**2. Protect against excess over splitting traffic equally between endpoints.** For a fixed blind lottery over live triples, let $m$ be its mixed share and let $R$ be its expected wrong releases minus the average of the two endpoints. The minimum possible worst-case $R$ is **$2m/9$**. Under a common handoff ceiling $h$ on every triple the value is **$2mh/9$**. It is attained by equal endpoint weights and uniform choice among the 18 mixed triples. These limits are per arrival. They are sharp even without invalids.

For a fixed row, write $o_z,n_z$ for the counts of a wrong valid answer $z$ among the old and new votes. Uniform mixed release of a wrong answer has probability

$$
M=\frac{1}{36}\sum_{z\ne Y}o_z n_z(o_z+n_z-2).
$$

If both endpoints release, $M$ is at most their average loss. If just one endpoint releases wrong, the other can match it at most twice, giving $M\le 1/2$. If the single release is correct no mix can release wrong. With two handoffs, a side can supply at most one agreeing pair and the other side can match at most twice, giving $M\le2/9$. Therefore $R\le(2m/9)P(H_O H_N)$. The lower witness has one randomly placed correct vote and two identical mistakes on each side, with independent positions. Every mixed triple releases wrong with probability $2/9$. Dilute by all-correct cases for the capped class.

[Independent proof](reviews/harm_referee.md) · [Verifier](reviews/harm_referee.py) · [Sharp width limits and binary qualification](reviews/final_referee.md#sharp-width-of-a-score-for-excess-harm). The bound compares with an endpoint lottery. To compare with the incumbent add $\Delta/2$. This is an average across the assignment, not a guarantee for every mixture or a bound on the number of individuals harmed.

## A safety budget can determine the information limit

For fixed schedules, allowing at most $b$ added errors per input uniformly over laws restricts the mixed share to $m\le\min(1,9b/2)$. Replace $b$ by $b/h$ under the common cap. Uniform designs attain both the safety limit and the [variance limit](reviews/exposure_referee.md). Hence, for three or more valid answers and **one extra error per thousand**,

| Allowed laws | Largest robust mixed fraction | Sharp worst variance × independent arrivals |
|---|---:|---:|
| Unrestricted | 0.45% | 222.222 |
| Every triple hands off at most 5% | 9% | 0.556 |

These are scenario bounds for unbiased comparison, not statistical power calculations. A cap on the single observed average handoff rate is weaker. The [joint solution](reviews/joint_referee.md) gives $K(h,m)=h/m$ for $0<m\le9/41$ and $0<h<1$. At $h=.05,m=.25$ it gives 0.211711, strictly higher than combining the two separate lower bounds by taking their maximum (0.20). The result follows from a finite observation program with a least-favorable signed derivative. [Rational certificates and numerical tests](reviews/joint_referee.py) include invalids. The substitution of a safety budget for a mixed quota can fail when a design adapts to earlier outcomes under a global expectation constraint. See the [two-arrival counterexample](reviews/harm_referee.md#why-unconditional-budgets-with-past-adaptation-differ).

## Did the failure actually happen?

The [decomposition](results/protection/contributions.csv) uses 50% uniform mixed traffic. Each entry is a change per thousand **total** inputs, relative to the equal endpoint lottery. Parentheses indicate a pointwise 95% source-group bootstrap interval based on 5,000 draws. These are full-information archive calculations.

| Turnover task | Neither would refer | Just one would refer | Both would refer | Net excess | Versus incumbent |
|---|---:|---:|---:|---:|---:|
| GSM8K | 0 | −0.253 | +0.548 | +0.295 (−0.232, +0.821) | +1.053 |
| SVAMP | 0 | 0 | +0.079 | +0.079 (0, +0.202) | −1.349 |
| GQA | −1.125 | −4.292 | +8.931 | +3.514 (+1.588, +5.374) | +11.764 |

On GQA, 887 of 2,000 cases were referred by both endpoints. Some mixtures instead issued a shared wrong answer. The +8.931 contribution alone has interval +7.897 to +10.040. These errors are offset by fewer wrong releases elsewhere. This is a deterministic consequence of regrouping recorded votes. The models were never assigned to a new live service. Selecting a particular mixed pair can even reverse the sign on the Jigsaw composition stress [in the independent recount](reviews/early_recount.md).

**Can the service detect its own audit harm?** Yes, in expectation. Subtract the mixture's average caught error from the endpoint comparator's caught error on shared anchors. A more precise [strict score](safety.py) uses a valid, wrong, agreeing pair. On endpoint handoff take $m/(1-m)$ times its frequency across the three pairs. On mixed handoff take minus the same indicator for the majority-side pair. Use zero on release. The within-side pair distributions match before masking, so their contributions cancel except for $R$. Neither estimator uses an automatic label.

[Safety diagnostics](results/protection/safety.csv). On GQA at half mixing the direct anchor SD is 13.596 per thousand, the pair score SD 4.350, both with three calls. That uncertainty is large compared to the +3.514 excess. Completing **all** handoffs and weighting the row's expected excess by its inverse handoff probability brings assignment SD to 0.641 but requires 4.725 calls per input. The early-stop estimator of **the replacement contrast** instead needs 3.808 calls for SD 5.612. It skips queries once neither endpoint can release wrong. Its log is not sufficient for the full excess score. These SDs condition on the archived sources and omit sampling uncertainty.


## What if new voters may veto but may never approve on their own?

This changes the escalation rule. Run old on every input. On an incumbent handoff obtain the truth and all three new votes. On a provisional release activate a challenge with probability $t$ and request $r$ random new votes without replacement. Any disagreement or invalid triggers adjudication and completion of the rest. The release, if any, is the original one. With $k$ dissenters among the three alternatives the observation probability on a provisional release is
$$
q=t\{1-\tbinom{3-k}r/\tbinom3r\}.
$$
On an original handoff it is one. Use $HD/q$ on its support and zero on survivors. If $k=0$ no difference is possible. The weighting is established [adaptive sampling](https://web.archive.org/web/20241119204122id_/http://www.asasrms.org/Proceedings/papers/1998_003.pdf). See the [independent proof and adversarial examples](reviews/veto_referee.md) for cost conditions where either design wins.

[Matched comparisons](results/protection/veto.csv). Primary turnover, activation one for a single challenger, and the other rates **calculated retrospectively** to match its expected incremental resource price (review 1, response .01). All score the same difference. Matching uses `extra_price` beyond old plus completing N on every original handoff. `loss_delta` instead compares with serving old alone, so charges those completions too. SD and veto consequences per 1,000 inputs.

| Task | One challenger SD | Two on a fraction SD | All three on a fraction SD | Random release audit SD | Prevented / correct diverted with one |
|---|---:|---:|---:|---:|---:|
| GSM8K | 1.857 | 1.840 | 1.823 | 11.294 | 0.758 / 2.780 |
| SVAMP | 4.041 | 3.979 | 3.917 | 23.866 | 1.905 / 2.381 |
| GQA | 4.569 | 4.419 | 4.548 | 11.818 | 15.167 / 17.000 |

The unselective comparator in this table also completes new on every acquired key. Its only price advantage comes from skipping the dissent screen. The selected one-vote check adds 32.167 referrals per thousand GQA cases and uses 5.346 calls per input including the original handoffs. Checking all three on one third of provisional releases costs less than checking one on all because there are no further roles to complete after a veto. A matched screen count is not a matched total workload. At matched resource price checking all three on 42.439% of GQA releases instead prevents 12.732 and diverts 19.098. The one-vote idea is useful for safety but shows no uniform precision advantage. [A constructed equal-cost example](reviews/final_referee.md#equal-prices-opposite-rankings) even reverses the ranking when two items share a group assignment. Exposure, price, service loss and latency answer different questions.

**One-sided certificate.** If at least one new vote is checked on every release, hidden differences satisfy $D\le0$. A new unanimous answer cannot differ from the old answer here. [Completing only on referral](results/protection/veto_sign.csv), the fixed SVAMP bank certifies a negative contrast on 11.11% of random one-vote schedules and 59.26% of two-vote schedules. These are exact over shared source assignments. With three votes the batch contrast is known. [Skipping completion](results/protection/veto_upper.csv) and using only the consulted subpanel's wrong agreement as an upper bound makes the corresponding probabilities round to zero and 35.12%. Checking fewer roles cannot establish a general two-sided ranking. On these public tasks, the simpler paired comparison resolves all three turnover batch signs from either-panel handoff labels alone.

[Logical batch certificates](results/protection/certificates.csv). To check the 10% audit proposal count the largest possible adverse change on every unpaid action difference. A purchased key reduces this worst-case ambiguity by an integer in $[0,2]$. Combine contributions within each source. Convolution of the source-wise Bernoulli gain distributions gives the exact probability of ruling out the other sign under independent group purchases. This uses the oracle to measure success of a rule that sees only purchased keys. It applies to the finite batch. On GQA the [bootstrap](results/protection/contributions.csv) 2.5% limit for the known lower endpoint is +2.468 and the 97.5% limit for the upper endpoint is +34.244 per thousand. These pointwise outer limits approximate transfer to new independent image groups from the same population. The ±2 total signs on the two math tasks do not survive source uncertainty.

## What the archived costs actually tell us

[X1 account](results/archive/archive_usage.csv) · [Definitions](../review_or_resample/costs.md) · [Recount](x1_cost.py). Llama and Gemma stay, Mistral is replaced by Phi. Each archived unaided chain is counted once across both writers. Entries below are expected totals over the 7,647 original arrivals. Fractional requests arise from averaging assignments.

| Use | Intended role requests | Attempts | Logical tokens | Labels | Mean modeled seconds per input |
|---|---:|---:|---:|---:|---:|
| Random endpoint | 22,941 | 23,672.5 | 8,789,805 | 2,874 | 3.57 |
| Complete opposite role only when needed | 23,292.5 | 24,069.5 | 8,936,092.5 | 2,874 | 3.72 |
| Four distinct roles, label only changed actions | 30,588 | 32,044 | 11,847,813 | 1,268 | 4.53 |

The second row costs 351.5 additional requests across all cases, a 1.53% increase. Its latency adds the sequential role after the longest concurrent request. Human waiting, queuing and changed batching are excluded. The last row is an offline comparison. It excludes costs of actually serving either policy. The file's USD fields are inherited amortized estimates, not spend in this investigation. ProEval lacks comparable telemetry. No token, price or wall-time values were inferred from those labels.
