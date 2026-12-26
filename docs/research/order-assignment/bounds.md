# What can we rule out before seeing the correct answers?

**Technical record for the [order assignment test](plan.md).** All comparisons below concern fixed binary decision rules applied to a fixed list of queries. They require the counterfactual votes in both orders. Finding an opportunity does not establish a gain. Finding a small enough ceiling can eliminate one. The [tests](../../../tests/test_order_assignment.py) use invented outcomes.

## One informative configuration

A judge chooses the same candidate in both orders, or always chooses the same slot. Call these responses stable and switching, respectively. Consider choosing one vector of answer orders, then either using it or reversing all three orders with equal probability. Every member is exposed to each order exactly half the time in expectation, on each item. Every distribution invariant to simultaneous reversal is a mixture over four such schedules. Independent randomization is the equal mixture of the four.

| Stable members | What determines majority accuracy after averaging over reversal? |
| ---: | --- |
| 0 | The majority reverses with the coin. It is correct half the time. |
| 1 | Two switchers either agree and control the vote, or cancel so the stable member decides. |
| 2 | A stable agreement determines the answer. A stable split leaves one switcher to decide with the coin. |
| 3 | The majority is fixed. |

Let $I$ indicate exactly one stable member, $H$ indicate that member is correct, and $O$ be the chance that the two switchers oppose each other under the assigned schedule. Take $H=O=0$ outside this stratum. Under independent orders $O=1/2$ inside it. The per-query difference in expected correctness from independent orders is

$$
I (O-\tfrac12)(H-\tfrac12).
$$

In particular, the fraction with $I=1$ divided by four bounds the absolute effect of **any** complementary assignment relative to independent orders. This can already rule out an effect of a specified size, even with extremely biased individual votes. The assignment rule maximizes the pilot mean of $IO$, without observing $H$. It has no general advantage. If the stable judge is usually right **where opposition increases** but wrong elsewhere, the policy can work. The reverse is possible even at the same overall stable accuracy.

The guarantee uses a symmetry stronger than marginal fairness. For example, three judges always picking slot A see a uniformly chosen order vector from 000, 011, 101 and 110. Each sees order 1 half the time, yet majority prefers candidate 1 three quarters of the time. This distribution is not invariant to reversing all bits. We exclude it. The argument concerns recorded binary response functions. Independent generation noise or reruns can change their measured stability. Exact algorithmic equality cannot establish that any model reasons in a particular way.

## When the question changes the right answer

For county $i$, let $p_{iX},p_{iY}$ be a rule's probabilities of choosing the larger of two candidate numbers, first when asked about X and then about Y. Those refer to the same candidates. Define $q$ for a second rule and $d=p-q$. The answer for one question must be the opposite of the answer for the other. Write $s_i=+1$ if the larger number is correct for X, and $-1$ otherwise. The gain on that pair is

$$
s_i c_i,\qquad c_i=(d_{iX}-d_{iY})/2.
$$

The sharp label-free ceiling for the absolute mean difference is therefore $\sum_i |c_i|/n$. Set $s_i$ to the sign of $c_i$ to attain it. Without the pairing restriction, the bound would be the mean of $|d|$ over individual questions, always at least as large. Two rules that always choose opposite numbers but both ignore the requested period differ on every decision yet have exactly equal accuracy. Their unpaired bound is 100 points and their paired bound is zero.

This applies to **any** fixed pair of binary procedures with known probabilities and paired opposite targets. The statement uses no source-specific constraints beyond the pairing. We can compute the actual answers from the county records. The point of hiding them for this calculation is to test the limit of what the forecasts and the pairing imply on their own. For an ambiguous reference or a pair that might share the same answer, the pairing assumption needs independent validation.

## One bound against all single members

For each member $j$, form the column $C_{ij}$ of coefficients above, comparing the same panel to that member. The best member is the one with the highest overall accuracy under the actual labels. We cannot choose a different labeling to make each individual look bad. A joint upper bound can be smaller than all the individual bounds.

For fixed deterministic labels the gain against the best member is $\min_j \sum_i s_i C_{ij}/n$. Its largest possible value over the unknown signs is $U_D$. Allowing each sign to be an expectation in $[-1,1]$ gives $U_R$. The usual finite minimax theorem for bilinear payoffs on compact convex polytopes gives

$$
U_D\ \leq\ U_R
=\max_{s\in[-1,1]^n}\min_{w\in\Delta_k} s^\top Cw/n
=\min_{w\in\Delta_k}\lVert Cw\rVert_1/n
\ \leq\ \min_j \lVert C_{\cdot j}\rVert_1/n .
$$

Here $w$ mixes the $k$ individual judges with **one global set of probabilities**. For a fixed labeling at least one member is as accurate as this mixture. The middle expression finds a mixture whose performance is close to the panel for every allowed labeling. The equalities concern the best accuracy in expectation over the label law, before the labels are realized. They do not describe picking a member for free after seeing test labels. A positive upper limit by itself provides no evidence that any gain exists. A negative deterministic upper limit means some member must outperform the panel under every admissible labeling, though its identity can depend on the labels.

**How different can the two limits be?** In the relaxed maximization introduce a scalar $t$ below each of the $k$ column payoffs. At an optimal vertex there are $n+1$ independent tight constraints. At most $k$ come from the payoffs. Consequently at most $k-1$ signs can lie strictly between −1 and 1. Rounding those to their nearest sign costs at most $\max_j |C_{ij}|/n$ per rounded pair for any one member, because the change in sign is at most one. Therefore $0\le U_R-U_D\le (k-1)/n$ for these accuracy differences, or the sum of the largest $k-1$ row maxima divided by $n$ if tighter. This is a deterministic approximation bound, not sampling error. With one pair, a coin, and two fixed members answering oppositely and changing across targets, $U_R=0$ while $U_D=-1/2$.

**Implementation.** [The solver](../../../src/fluoroscope/order_assignment.py) groups identical rows of $C$. For the tested schemes, multiplying coefficients by 48 gives integers, since two orders, two targets and uniform ties among one to four assignments suffice. Each grouped row with count $m$ contributes $(2u-m)$ times that row for an integer $u$ from zero to $m$. We solve this small integer program for $U_D$ and re-evaluate its realized sign vector, and a separate absolute-value linear program for $U_R$. The bound itself does not need a grid. Exhaustive tests compare all possible truths on small arrays and include a case where the relaxation is strict. The application checks that the observed gain never exceeds its deterministic ceiling.

### Scope and precedents

Disagreement certificates for fixed predictions already exist, including [Balachandran, sections 3–4](https://arxiv.org/pdf/2609.17560). [Balsubramani and Freund](https://proceedings.mlr.press/v40/Balsubramani15.html) study minimax aggregation under constraints on correctness. [Wang et al.](https://arxiv.org/pdf/2612.11523) show the difficulty of choosing a majority or individual from unlabeled votes. Our calculation uses a known relationship between two targets and asks for the **largest feasible panel advantage** over all fixed members together. It limits what could be gained from these observations. It cannot identify which action to take in general. We have not established priority for the calculation.
