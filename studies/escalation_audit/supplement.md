# EA1 · What changes when an escalation permits more votes?

**Exploratory, 28 December 2026 UTC.** The [locked comparison](contest.md) capped inference at three roles. After seeing the results we tested [one relaxation](supplement_plan.md) on the same records. A handoff can now trigger up to three more isolated votes. It never changes the live action or who gets labelled. An extra vote must be the same potential response it would have been in a live panel, even when requested later. This stronger stability assumption is unverified.

**Practical distinction.** There are three different objectives. They lead to different designs.

* **Protect against arbitrary distributions.** In the multiclass model the [strict minimax variance coefficient](reviews/exposure_referee.md) is 16/9. With extra calls only on escalation the [sharp coefficient](reviews/completion_referee.md) is 1.549791. A randomized **fourth vote** is enough to reach the latter value. This is a variance statement per independent arrival for unbiased estimators. The required mixed exposure is about 75% and the score can vary substantially even on correct automatic decisions.
* **Reproduce sparse signed differences.** Up to six votes can be necessary even though a fourth vote attains the variance limit. The maximum uniform probability of retaining a nonzero paired sign is $\min(m,1/2)$ with mixed assignment probability $m$. A deterministic four-arm construction attains half retention at $m=1/2$.
* **Decide a finite batch.** When both outputs can be computed and either handoff earns a key, start with the sum of known differences $s$ and the number of differing automatic answers $k$. The sharp outer endpoints are $s-k$ and $s+k$. If $|s|>k$, no labels on automatic decisions are needed to establish the batch direction. This simple procedure resolved all three primary turnover banks. It does not require serving a mixed panel.

## A signed score with conditional completion

Let $D$ be the new minus old wrong automatic release on an item. Fix one of nine partitions of the six roles into complementary mixed triples, or choose it uniformly in advance. With equal probability assign old, new, or either mixed triple. On automatic release return zero and ask nothing. On a mixed handoff calculate $D$. On an endpoint handoff return $D$ only if some mixed half would have released, and zero otherwise. Stop a query chain once its output is determined. [Implementation](completion.py) · [independent recount and cluster counterexample](reviews/early_recount.md)

If $D\ne0$, one endpoint releases wrong. Two distinct releases force both mixtures to escalate. If only one endpoint releases, one or both mixtures escalate. In the former case the referring endpoint supplies the second copy of $D$. Therefore across the four choices the score multiset is $\{0,0,D,D\}$, also valid at zero. Estimate the contrast by **twice the mean over all assignments**, never by dividing by the number of nonzeros. This copies the product of a fair independent bit and $D$, without an observed retention indicator. For independent inputs its variance coefficient is $2E|D|-\Delta^2$. A shared assignment within a source preserves individual marginals but can change the joint law.

For any distribution of triples let $q$ be the probability of referral conditional on all six votes. The [general proof](reviews/extension_prior.md) gives the sharp minimum on the nonzero support and a six-vote worst-depth obstruction. The ordinary inverse-probability estimator uses $HD/q$ and zero on releases. It has second moment $E[D^2/q]$, interpreting $0/0$ as zero. With balanced roles at 50% mixed exposure this is at most $2E|D|$. Full weighting may therefore be more precise than reproducing the ternary experiment. Thinning has the advantage of enabling an exact iid conditional sign test. The [exposure table](results/extension/exposure.csv) reports variance limits and amplitude, including caps where access to extra votes cannot improve worst-case variance.

When the endpoints **share a voter**, conflicting automatic releases are impossible. Assign only old or new equally. On handoff the shared positions must be unanimously wrong for the other endpoint to release wrong. Only then complete the other endpoint until release becomes impossible or confirmed. Any nonzero $D$ appears under just the referring endpoint, with probability half. This is a different comparison.

## Cost and precision on actual rows

All numbers below are expectations over replay assignments. Calls include screening and the extra role requests, with exactly one label for each live escalation. SD is the **finite-source assignment** SD per thousand inputs. It does not measure uncertainty about new populations. These independent group lotteries differ from the primary fixed quotas.

| Policy | Mixed share | GSM8K SD | SVAMP SD | GQA SD | GQA calls per item | GQA excess wrong / 1,000 |
|---|---:|---:|---:|---:|---:|---:|
| Four arms, random partition, stop early | .50 | 2.144 | 3.499 | 6.144 | 3.551 | +3.514 |
| Complete all handoffs, weighted | .50 | 2.006 | 3.499 | 5.612 | 4.725 | +3.514 |
| Complete all handoffs, minimax controls | .754 | 18.157 | 35.448 | 11.098 | 4.722 | +5.296 |
| Only one extra, minimax | .754 | 18.448 | 35.695 | 16.655 | 3.574 | +5.296 |

[Complete comparison](results/extension/completion.csv). Excess is relative to serving the two endpoints equally. The GQA four-arm policy adds 351.4 assumed harm units per thousand from wrong releases alone at the [planning prices](plan.md). The extra resource expense is only 2.92 units. Comparable precision to an offline paired design does not justify exposing real users. The lower variance ceiling of the four-vote rule is a poor reason to choose it here. A short two-voter live link could need four more roles and was excluded from this comparison.

On X1, comparing Llama/Gemma/Mistral to Llama/Gemma/Phi, the common-role coin needs only **55.25, 19.75, 40.48, 52.16 and 60.25** additional votes per thousand TabFact, BoolQ, SemTab, SciTail and RuleTaker inputs respectively. Their assignment SDs fall from 12.41, 8.48, 26.29, 14.97 and 12.03 with the [ordinary overlap comparison](results/assignment.csv) to 5.12, 3.50, 10.10, 7.20 and 5.98. The sample is the same 7,647 released cases. A full turnover cannot be tested here. The two SD series use different lotteries. Use the subsequent [matched comparison](shared.md) to separate the effect of assignment from the effect of an extra call and compare with a stronger three-call baseline.


## Audits, anchoring and the meaning of a sign

The [batch calculation](results/extension/certify.csv) uses all known one-sided contributions, with a reference if either endpoint refers. GSM8K, SVAMP and GQA have $(s,k)=(2,0),(-2,0),(36,8)$. GQA's interval is +14 to +22 per thousand. A 10% chance of replacing a handoff reference by the referring panel's valid majority when present gives +15.45 to +23.45 in expectation. Even an arbitrary change on each eligible handoff with probability .10 gives +5.10 to +39.95. [Anchoring stress](results/extension/anchoring.csv) is a hypothetical error mechanism. An adversary choosing *which* cases to corrupt is more dangerous, as the [targeted label changes](results/labels.csv) show.

One can buy 10% of all action changes, add 10% of conflicting releases to routine handoffs, or bound unbought conflicts instead of weighting them by ten. [Group lotteries](results/extension/group_sign.csv) charge the same six calls to every jointly screened item, zero for unscreened items, and use a shared audit coin within each group. On all GQA groups the first alternative uses 54.5 labels in expectation with simulated SD 18.29 per thousand, the second 1,424.8 labels with SD 3.88. The latter budget includes 1,424 operational handoffs. On this census it is cheaper to use the already decisive interval with no exceptional purchase. In the StrategyQA pilot the known sum is −11 with 28 unresolved conflicts. Even the best order needs nine exceptional labels to fix the direction, and the worst takes 16. The oracle order is for accounting only. These alternatives differ from the original 10% random audits of automatic answers.

## Finite-population protection against influential groups

For source $g$ use an independently randomized arm, with inverse assignment weights. Sum its logged lower and upper contributions as $L_g,U_g$ after multiplying by $G/N$ for $G$ groups and $N$ inputs. Choose $B$ **before** outcomes to bound both absolute group totals using the maximum source size and enumerated log support. For the five fractions $f \in \{.125,.25,.50,.75,.95\}$ form

$$
E_+=\tfrac15\sum_f\prod_g (1+f L_g/B),\qquad
E_-=\tfrac15\sum_f\prod_g (1-f U_g/B).
$$

If the true batch contrast is nonpositive, then $\sum_g E L_g\le0$. For each fraction independence and the arithmetic-geometric mean inequality bound the expected product by one. The argument reverses for $E_-$. At a **fixed horizon** one statistic reaching 40 favors the corresponding direction. Conflicting decisions abstain. Markov's inequality and a union bound give at most 5% probability of either declaration at a null. No fixed-quota or optional-stopping guarantee is implied. This is an application of established [betting methods](https://arxiv.org/pdf/2010.09686) with a simple heterogeneous-group argument.

[Exact synthetic witness](results/extension/cluster_null.csv). The nominal quota interval in the [review](reviews/validation.md) gives 25.05% false directions. The grouped test with independent half sampling gives zero on its 256 possible informative allocations. In **2,000 new assignments per method per bank**, even GQA resolves correctly only 2.35% of the time with paired half sampling and 1.95% with early stopping over random partitions. These are descriptive simulations, not guarantees for the observed population. The extreme conservatism can lose even a *fully observed* census sign because this generic test ignores deterministic knowledge. Use logical completion there. Conditional inference for these fixed cases differs from extrapolating to new sources.

[Centering diagnostic](results/extension/centering.csv). Subtracting constants that sum to zero from the dense eight-arm terms in the quota replay reduces SVAMP SD from 38.91 to 14.35 per thousand but raises GQA SD from 27.87 to 29.13. The sign experiment itself requires iid assignments and keeps its constants.

[Monte Carlo sensitivity](results/extension/precision.csv). For the full-information equal-task contrast +5.053, the original lower bootstrap limit +0.093 has a Monte Carlo order-statistic range of −0.052 to +0.335 per thousand. An independent 50,000-draw rerun gives +0.224 to +9.835, with lower-limit range +0.175 to +0.293. All keep the same three tasks fixed. Neither run supplies evidence that tasks in general have the same sign.
