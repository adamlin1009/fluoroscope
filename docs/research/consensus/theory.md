# How much can a majority move if every judge and every pair stay equally good?

**Mathematical research note · 26 December 2026.** This is an extremal calculation, separate from the [PandaLM measurements](README.md). It grew out of a three-judge example supplied by the investigator. The proofs and checks are internal. Priority in the literature and independent verification are open.

## Answer under a fair joint reversal

Each comparison has a binary reference. Each judge has a fixed answer to each of the two possible presentations. A *schedule* specifies the order for each judge, then either uses the entire vector or its bitwise complement with probability one half each. A policy can mix schedules. Thus for every comparison each judge sees each order equally often in expectation, under either policy. The judges need not be independent.

Hold fixed between policies the **aggregate joint correctness table of each named pair** and the **fraction of unanimous ballots**. Each judge has the same accuracy $p$. For $n=2m+1\ge3$, write $D=m^2+5m+3$. The largest possible absolute change in expected majority accuracy is

$$
\boxed{\displaystyle \min\left\{\frac12,\ \frac{n(m+2)}{D}\min(p,1-p)\right\}.}
$$

This is a maximum over response tables and policies. We fix the equality of pair tables and unanimity **between** policies, without prescribing their values. With unequal individual accuracies, substituting their mean for $p$ gives an upper bound. Attainment below uses equal accuracies.

| Judges, each 75% accurate | Majority before | Majority after | Largest gain | Unanimity both times | Error among unanimous before → after |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 3 | 62.50% | 87.50% | 25.00 points | 62.50% | 0 → 20.00% |
| 5 | 63.24% | 92.65% | 29.41 points | 48.53% | 0 → 15.15% |
| 7 | 61.11% | 93.52% | 32.41 points | 41.67% | 0 → 15.56% |

[Exact results](extrema.csv) · [Constructions and count inequalities](../../../src/fluoroscope/order_limits.py) · [Separate optimization](../../../scripts/verify_order_limits.py)

Each row is a different constructed population. The three-judge example attains its limit. At five and seven the *direction* of change in unanimous errors is not inevitable. The [threshold identity](#why-the-three-judge-identity-changes) and [counterexamples](constructions.csv) explain why. In practice a particular archive can impose [much tighter limits](bounds.md).

## Proof of the upper bound

Consider one comparison and two schedules. Sort the two counts of **erroneous votes** produced by the original schedule as $a\le b$, and those of the alternative as $c\le d$. Two orientations of either schedule use each of the judges' recorded replies exactly once, so

$$ T=a+b=c+d. $$

Write $G$ for the number of majority failures before minus the number after, across both orientations. Write $H$ for the same before-minus-after difference in the number of unanimous ballots, counting both all-right and all-wrong. Let $B$ be the change, in that same direction, in the number of pairs that are both wrong. Then

$$
B=\binom a2+\binom b2-\binom c2-\binom d2=cd-ab.
$$

The central per-comparison inequality is

$$
D G \ \le\ (m+2)T+(m+1)H+B. \tag{1}
$$

A change of two majority failures would require $T\ge2m+2$ on one side and $T\le2m$ on the other. Thus $|G|\le1$, giving the first bound of one half. The rest of the proof checks (1).

1. **No gain, $G\le0$.** For $T=0,1$ the two sorted pairs coincide. For $2\le T\le 4m+2$, use $H\ge-2$ and $B\ge-T^2/4$. The concave quadratic $(m+2)T-T^2/4$ is at least $2(m+1)$ at both endpoints and therefore throughout the interval. The right side is nonnegative.
2. **One failure becomes zero.** Write $T=m+1+x$ with $0\le x\le m-1$. The original pair includes one failure, so $a\le x$ and $ab\le x(m+1)$. The new votes have $d\le m$, so $cd\ge m(x+1)$. Hence $B\ge m-x$. Neither new ballot can be unanimous. When $x=0$ the original pair includes a zero. Thus $H\ge \mathbf{1}_{x=0}$. The right side of (1) is at least $m^2+4m+2+(m+1)(x+\mathbf{1}_{x=0})\ge D$.
3. **Two failures become one.** Now $T\ge2m+2$. The new pair has at most one unanimous ballot and $d-c\le 2m$. Therefore $H\ge-1$ and $B=((b-a)^2-(d-c)^2)/4\ge-m^2$. The right side of (1) is at least $(m+2)(2m+2)-(m+1)-m^2=D$.

Average over comparisons and any coupling of the two schedule choices. Equal unanimity makes $\mathbb{E}H=0$. Equality of the pairwise tables makes $\mathbb{E}B=0$, since each term is a pair's joint error probability counted twice. Also $\mathbb{E}T=2n(1-p)$ and $\mathbb{E}G=2\Delta M$. Hence $\Delta M\le n(m+2)(1-p)/D$. Exchanging the policies gives the absolute bound. Complementing every correctness bit preserves the hypotheses and the absolute majority change, giving the bound with $p$ in place of $1-p$.

Only equality of the **sum** of joint error probabilities is needed for this upper bound. The examples below preserve the stronger named-pair condition.

## A construction attaining the bound

Divide judges into left and right groups of sizes $m$ and $m+1$. A row $(l_0,l_1,r_0,r_1)$ specifies how many judges in each group are wrong for presentations 0 and 1. In each group mark the first specified number of judges wrong. Rotate the names by a uniform cyclic shift, the same shift for both presentations and independent across groups. The rotations are part of constructing the response population. They can be enumerated as distinct items.

Compare a shared order against reversing the entire right group, in both cases followed by a fair common flip. Before and after totals are $(l_0+r_0,l_1+r_1)$ and $(l_0+r_1,l_1+r_0)$.

For $m\ge2$, set $t=(m-1)(m+1)^2/(m^2(2m+1))$. This lies in $[0,1]$. Divide the masses below by $m+2$.

| Row | Mass before normalization | Error counts before | Error counts after | $H$ | $B$ |
| --- | ---: | --- | --- | ---: | ---: |
| $(0,1,0,m)$ | 1 | $0,m+1$ | $m,1$ | 1 | $m$ |
| $(0,1,1,m)$ | $m(1-t)$ | $1,m+1$ | $m,2$ | 0 | $m-1$ |
| $(1,m,0,1)$ | $mt$ | $1,m+1$ | $2,m$ | 0 | $m-1$ |
| $(0,m,m+1,1)$ | 1 | $m+1,m+1$ | $1,2m+1$ | −1 | $-m^2$ |

Each row has $G=1$. Both $H$ and $B$ sum to zero with these weights. Within-group pair distributions are unchanged because each group still receives both presentations. The independent rotations give every cross-group pair the same change in joint error probability, which must then be zero. The four cells of each pair table follow from this probability and its two fixed marginal rates.

The unnormalized total number of errors over both presentations is $D$. The left group's share is $2m+1+m^2t=mD/(2m+1)$, exactly proportional to its size. Rotations equalize all individual rates. Thus each member's error rate is $q_*=D/(2n(m+2))$, attaining a majority gain of one half.

For **three members**, use the first and last rows alone with equal probabilities. They give $q_*=1/2$ and the same gain. Mixing this with half all-correct comparisons gives the investigator's 75% example.

For any required error rate $q=1-p$ there are three cases.

- $0\le q\le q_*$. Use the construction with probability $q/q_*$ and otherwise make every vote correct in both presentations.
- $1-q_*\le q\le1$. Complement the low-error construction at $1-q$ and exchange the two schedules by swapping the right group's two stored responses. Complementing and exchanging each reverse the sign of the effect, preserving the gain together.
- $q_*< q <1-q_*$. Mix the two endpoint populations. Both give a gain of one half under the same two schedules.

The equalities survive mixing. For rational rates these constructions are finite tables with repeated rows. For arbitrary real rates they define distributions. This proves sharpness.

## What if every vote margin must stay fixed?

With three or five judges the same 75% constructions already preserve the entire vote-margin histogram. With seven, imposing that stronger condition reduces the maximum from $35/108$ to $21/68$.

For seven judges let $H_j$ count the before-minus-after change in ballots with minority size $j$. A finite certificate is

$$
17G\le 3T + 6H_0 + H_1 - H_2.
$$

Check every $T=0,\ldots,14$ and both $a,c$ from $\max(0,T-7)$ to $\lfloor T/2\rfloor$, with $b=T-a$ and $d=T-c$. This exhausts the possible sorted counts, including a superset of feasible ones. Taking expectations cancels all $H_j$ and gives $21/68$ at 75%. The following six rows, using the same block construction with masses divided by 204, attain the bound.

| $(l_0,l_1,r_0,r_1)$ | Mass |
| --- | ---: |
| $(0,0,0,0)$ | 78 |
| $(0,3,0,1)$ | 21 |
| $(0,1,1,3)$ | 10 |
| $(1,3,0,1)$ | 32 |
| $(0,1,2,3)$ | 21 |
| $(0,3,4,1)$ | 21 |

## Why the three-judge identity changes

Let $K$ be the number correct, $S=E[K]$ and $M=P(K>m)$. At threshold $m+1+\ell$ for $\ell=1,\ldots,m$, let $U_\ell$ be the probability of reaching that threshold on either side, and $W_\ell$ the probability of reaching it on the wrong side. Start at $m$, add one if the majority is right and count each further matching vote with a plus sign for a correct majority and a minus sign otherwise. This gives $K$ exactly. Taking expectations gives

$$M=S-m-\sum_{\ell=1}^{m} U_\ell+2\sum_{\ell=1}^{m}W_\ell.$$

Only at three does this sum have just the unanimity term. A different sufficient condition is to fix the correctness distribution of **every proper subset**. In that case summing over any omitted bit gives zero change, so the change of mass at any binary vector $x$ is $(-1)^{|x|}\delta$, where $\delta$ is the change at the all-wrong vector. Summing from $m+1$ through $2m+1$ by Pascal's identity gives $\Delta M=(-1)^{m+1}\binom{2m}{m}\delta$. The multipliers are $+2,-6,+20$ for three, five and seven. Fixing every pair alone does not impose those higher-order restrictions.

## Checks and scope

- [Integer enumeration](verification.csv) tests (1) on 170,700 pairs of orientation counts, covering odd sizes 3 through 51. The argument above covers all odd sizes.
- The [numerical optimizer](../../../scripts/verify_order_limits.py) assigns mass directly to each of $4^n$ two-order response tables. It imposes equality for every pair separately and tries each possible size of the flipped group. It knows neither the formula nor the attaining rows. It checks fixed schedule pairs up to seven members. The proof also covers mixtures.
- The controls are aggregate over items. The response table and both possible orders for **each individual** are held fixed on each item. Pairwise results need not stay fixed within an item. An unconditional fair marginal for each judge alone does not imply jointly reversible schedules. Ties, abstentions, fresh generation noise and an arbitrary dependence structure across repeated trials lie outside this calculation.
- These worst cases do not establish that order manipulation has large effects on real models. The measured [complete-case limit](bounds.md) at any equal unanimity rate was below one point on both development trios.

Run `uv run --locked python scripts/verify_order_limits.py artifacts/consensus-math` from the repository root. No model, reference data or external service is needed.
