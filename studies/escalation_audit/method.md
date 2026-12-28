# How to compare two panels when only referrals have labels

**EA1 · Estimator and limits.** Use one stable population. Assign whole sources to panels at random, with positive probabilities for every arm in the chosen design. For a question the log contains the assigned identities, their private votes (including failures), permitted covariates, and the answer key **only on referral**. Every vote must be valid and unanimous to release. Separate the estimator from the scorer that knows all six votes and the reference. [Log contract](feedback.py) · [Protocol](contest.md) · [Independent checks](reviews/validation.md)

Write $H_a=1$ for referral by panel $a$, $w_a$ for the indicator of a wrong release and $W_a=Ew_a$. The target is $\Delta=W_N-W_O$ for new and old panels, in probability units below. Positive favors old. Referral contributes zero to this particular harm, even though it costs work. Report $1-EH_a$ alongside it. Error among releases is $W_a/(1-EH_a)$ when defined. An estimate of $\Delta$ and both coverages generally determine neither absolute risk nor the ordering of those ratios.

## 1. Look for something that cancels

If every automatic answer would equal a common reference action $g$, set $L_g=1$ for a wrong reference action, zero for a correct or undefined one. Then

$$
W_a=E[L_g]-E[H_a L_g].
$$

The second term is observable if the reference action can be reconstructed on handoff. The first must have the same mean in both arms. For services deciding whether to ship **the same proposal**, use the proposal itself. For unanimous panels use a shared voter. Subtract rates of **caught errors per arrival**, including a zero on each automatic case. This does not impute correctness there.

With no shared voter, randomize a third arm $B$ with one old and one new representative. Call their losses $L_o,L_n$. Their losses coincide on bridge releases, so

$$
\Delta = E_O[H_O L_o]-E_N[H_N L_n]+ E_B[H_B(L_n-L_o)] .
$$

Each mean uses only its own assigned arm. In the [StrategyQA census](reviews/recount.md), the three sums if each arm saw all 1,603 inputs are 189, −128, −86. They sum to −25, exactly 170 minus 195 wrong releases. With one arm per source only sampled portions of those three sums are observed. A bridge may itself release mistakes.

**Boundary.** With unrestricted laws and uninformative side information, a path of shared voters is necessary and sufficient for universal identification under unanimity. For necessity give every voter in one connected component the answer A and everyone in another B. Change the key only there. All logged answers and visible keys stay fixed, yet the ranking reverses. An identical second stratum of failures in both worlds ensures positive referral rates. Extra covariates, restricted support or observed margins can narrow the [identified set](reviews/bounds.md) in particular populations.

With a fixed allowance of $t$ dissenters and strict majority thresholds, require edges sharing at least $2t+1$ stable voters. This number guarantees their majority is the release. Two shared votes in a 4-of-5 rule can split, letting the other votes select opposite automatic answers. Three suffice. For different dissent budgets a pairwise path is only sufficient. Use the full signal matrix. [Necessity proof, mixed-threshold counterexample and covariance](reviews/identification.md).

## 2. Use the overlaps of pairs

The fitted comparison uses both endpoints and all 18 ways of combining two members of one with one of the other. Start with $F_O,F_N,G$ equal to one on a pair agreeing on the same **wrong valid** answer, zero elsewhere. The first two score within-panel pairs. $G$ always takes the old vote first. Fit optional values only on disagreement or invalidity. Keep the equal valid cells fixed to the shared loss.

* On old referrals record the average of its three $F_O$ values. On new referrals record minus the average of its three $F_N$ values.
* On a referral with old votes $i,j$ and new vote $k$, record $(G(i,k)+G(j,k))/2-F_O(i,j)$. With two new votes $i,j$ and one old $k$, record $F_N(i,j)-(G(k,i)+G(k,j))/2$.
* On every release record zero. Sum the two endpoint means plus the **average of the nine arm means** for each mixed orientation. Unequal allocations affect precision, not these coefficients.

To see why this works, temporarily imagine the key was visible everywhere. The mixed expressions already vanish on release. Every old–new pair cancels between the two orientations and every same-side pair appears equally often. The mixed averages therefore sum to the new within-panel mean minus the old one. Adding the signed endpoint referral scores leaves just the within-panel scores on releases, namely $w_N-w_O$. This is a pointwise identity before randomization. It permits arbitrary dependence among voters. It requires stable pair scores across assignments. Stable individual error rates alone can fail by [250 per thousand in a constructed null](reviews/efficiency.md).

`pairs_bal` uses the zero defaults. `pairs_fit` learns 18 nuisance values and floors arm probabilities at .01. All fitting used the two pilot tasks. Allocate by estimated score SD divided by the square root of expected arm cost, subject to floors. The [fit](design.py) is an alternating heuristic. Each shared endpoint supplies **one** vector of contributions to all paths. Its covariance includes the cross terms. Never count overlapping paths as independent data.

## 3. Choose uncertainty for the actual randomization

For a fixed bank with $G$ groups and $N$ inputs, sum the weighted score within each group and scale it by $G/N$. Call the potential total $f_{ag}$ for arm $a$, including its identity weight from above. Sum observed arm means. Under uniform fixed counts $n_a$ the exact conditional variance is

$$
\sum_a S_g^2(f_{ag})/n_a - S_g^2\!\left(\sum_a f_{ag}\right)/G ,
$$

using finite variances with divisor $G-1$. Include an unassigned stratum with zero contribution when sampling fewer groups. The last term requires the complete bank. The first term estimated within arms is conservative in expectation for that variance. A normal interval can still fail badly. For fresh sources one must also account for sampling and variable group size. [Derivation](reviews/efficiency.md) · [Fixed-batch alternatives](batch.md)

For a different design, take independent arrivals and independently choose one of eight triples with equal probability. These are the endpoints, $(O_i,O_{i+1},N_i)$ and $(O_i,N_i,N_{i+1})$ for $i=0,1,2$ cyclically. On an endpoint let $T$ be the **sum** of agreeing-wrong pair indicators on referral. On a mixed referral subtract the same-side indicator from the indicator that at least one of $O_i,N_i$ failed to give the correct valid answer. Set $T=0$ on release. In all cases $T$ is binary. Give $C=2T-1$ a positive multiplier on old-majority arms and a negative one on new-majority arms. Cancellation gives

$$
P(C=+1)=\tfrac12+\tfrac38\Delta .
$$

An exact binomial test follows. For three or more possible valid answers a constructed family makes the **entire permitted log** simulable from this one sign per arrival. No decision rule in that model can do uniformly better at the specified two directions and null. The construction, proof, numerical cutoff checks and scope are in the [independent minimax review](reviews/minimax_referee.md). The lower bound does not transfer to binary-only tasks, extra labels, a fourth vote, informative side information or a known low referral cap. The sign test remains available on binary tasks. The count law requires its own independent design.

## 4. Check whether a cheaper comparison is identified

If both endpoint votes can be collected for the same input, identical actions cancel. A label when **either** refers identifies every other contribution except conflicting releases. If the known signed sum is $D$ and $k$ releases conflict, the sharp finite range is $[(D-k)/N,(D+k)/N]$. Under a single correct answer each conflict can favor either endpoint. With more than two classes both can be wrong. Seek additional labels only if the residual uncertainty matters. If just one randomly live endpoint supplies labels, weight the observed one-sided contributions by the inverse live probability and add uncertainty for that sampling. A bound on a recorded batch is not a future-population confidence interval.

The [evidence](evidence.md) separates these information regimes. [Protection](protection.md) prices the potential mistakes of the audit itself. [Extensions](supplement.md) test additional calls after referral. [Precedents](reviews/literature.md) include common-baseline cancellation, partial monitoring and active disagreement sampling.

## Minimal masked-log check

This synthetic example runs from the repository root after [environment setup](reproduction.md). The arguments are an assigned panel, rows of three votes in role order, and a vector of references or −1. Answer codes are nonnegative. A vote of −1 means invalid. A reference of −1 means the key must remain hidden. These two scores have different randomization requirements. The same observations are used **only** to check encoding. No interval is claimed from these two examples.

```python
import numpy as np
from studies.escalation_audit.design import plans
from studies.escalation_audit.feedback import Feedback, OLD, bit
from studies.escalation_audit.planning import config

log = Feedback(OLD, np.array([[1, 1, 0], [1, 1, 1]]), np.array([0, -1]))
np.testing.assert_allclose(plans(config())["pairs_bal"].score(log), [1 / 3, 0])
np.testing.assert_array_equal(bit(log), [1, -1])
```

In the first row the two reviewers who agreed were wrong. Only one of the three pairs on the old panel both agreed and erred. In the second row the key is unknown. The negative sign there comes from centering the arm score. An individual minus sign never certifies a correct release. For balanced pairs, `Plan.score` already includes the factor of 1/9 on a mixed arm. For an actual dense experiment, concatenate `bit` outputs across independently and uniformly assigned cyclic triples, one row per independent item. Use `exact.sign_ci(signs, "eight")` **once** at the fixed horizon for the conventional interval. The exact randomized boundary in the [minimax calculation](reviews/minimax_referee.md) is distinct.
