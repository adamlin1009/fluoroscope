# When only routine handoffs permit extra votes

28 December 2026 UTC. Independent exploratory check after the EA1 lock. I used [the plan](../plan.md), [the comparison protocol](../contest.md) and constructed rows. No archive results enter these deductions. I take the full joint law of the six isolated votes and the answer to be stable across assignments and between live and deferred requests.

**Verdict.** Full completion can reproduce the signed result of randomly keeping half the paired cases. For estimating the mean, **one extra vote per handoff** already lowers the unrestricted minimax variance coefficient from [16/9](minimax_referee.md) to **1.549791061884**, the same guarantee obtainable by completing every handoff. It needs a more involved score. This comparison counts arrivals and offers little justification by itself for running hybrids in service. If at most one third of traffic can use them, the strict three-vote design with suitable weights already attains the sharp completion variance bound. For rare errors the simple sparse estimator can be much better than the estimator that attains the worst-case bound.

## Observation and unbiased estimators

Let $J$ denote a live triple with known probabilities $p_j$. It releases only a valid unanimous answer. On handoff observe all six votes $v$ and the truth $y$. On release see just the assigned votes. Write $D=W_N-W_O$ for the difference of incorrect release indicators on the two original endpoints, $\Delta=ED$, $H$ for the live handoff indicator and

$$
q(v)=\sum_j p_j H_j(v).
$$

If $D=0$ whenever $q=0$, return $D/q$ on handoff and zero otherwise. Conditional on the latent row the mean is $D$ and second moment is $D^2/q$, with $0/0=0$. Every live assignment under consideration here satisfies the support condition except endpoint-only assignment. This is ordinary inverse-probability weighting. The [literature review](literature.md) describes closely related randomized first screens with second screens on positives. My novelty assessment concerns the particular support, variance and cost deductions below. No priority claim.

For a release on arm $j$ choose any fixed score $c_j$ that uses only its visible information. On handoff compute

$$
r(v)=\sum_{j:H_j(v)=0}p_j c_j(v_j),\qquad
Z=(D-r)/q.
$$

Use $Z=c_J$ on actual releases. The necessary compatibility constraint is $r=0$ on $q=0$ rows in these designs. Then

$$
E[Z\mid v,y]=D,\quad
E[Z^2\mid v,y]=\sum_{j:H_j=0}p_j c_j^2+(D-r)^2/q.
$$

These scores exhaust the single-row, universally unbiased class after averaging out the chosen arm and private randomness on completed handoffs. For fixed scores on releases, the handoff mean must equal the displayed residual, and averaging cannot increase variance. This makes a finite library of release controls a convex least-squares problem if representative development rows are available. Fit on independent data with the compatibility constraints imposed. No released item needs its hidden votes to implement the estimate.

Two fair complementary mixed triples, e.g. $O_0O_1N_2$ and $N_0N_1O_2$, suffice for $q\ge1/2$ whenever $D\ne0$. If both release, their consensus answers either coincide or force both endpoints to hand off. Thus $D=0$. A single dissenter among five equal wrong votes gives equality. Because every pair of release tokens is possible when $q=0$, the only compatible release controls for this design are opposite constants. Its minimax variance is exactly $2/n$. To see the lower bound, fix truth 0 and choose one position to vote 0 among five 1s. Within each of the two triples put total probability $1/2$ on its dissenters, allocating conditional mass $(1+\theta)/2$ to dissenters from old and the rest to new. Every row has $D=\pm1$ with $ED=\theta$. A release carries no information about $\theta$ and occurs half the time. Handoff reveals the sign and has information 1 at zero. Thus each independent arrival supplies information $1/2$ at zero. Standard covariance with the summed score gives the bound for unbiased estimators.

## Exact simulation and its limit

Allocate mass $1-m$ equally to endpoints and mass $m$ uniformly over all 18 mixed triples, or over the six cycles specified below. On any row with one endpoint releasing and one failing, $q\ge1/2$. To see this, there is at least one vote differing from the consensus and every role is included half the time. A live triple containing such a vote either mixes with the consensus side or is the entire failing endpoint. Conflicting unanimous releases have $q=m$. Thus $q\ge\rho=\min(m,1/2)$ whenever $D\ne0$.

On a completed handoff with $D\ne0$, return $D$ with probability $\rho/q$ and otherwise zero. Return zero in every other case. For each latent row the result has the exact distribution of $B D$ for an independent $\operatorname{Bernoulli}(\rho)$ variable $B$. It does not reveal the indicator $B$ separately. At common $\rho$ this reproduces the *ternary score* of paired thinning, including the count of active signs, under iid assignment. Using the conditional mean instead of the last coin gives the original weighted estimator after dividing by $\rho$, with weakly smaller variance.

No release can output a nonzero result in any exact universal simulator. Its transcript is possible with all six votes equal. For the six single-dissenter rows, the dissenter must be touched with probability at least $\rho$ in each position. Until then the path matches that on the all-equal row, even for adaptive live queries. Hence $6\rho\le3$. Conflicts require a mixed panel, giving the cap bound for preassigned panels.

**Five observations cannot match this ternary experiment.** Fix truth 0. Consider all six-bit strings uniformly conditional on even parity or uniformly conditional on odd parity. Every set of at most five bits is uniform under either law, so every adaptive transcript limited to five distinct votes per source has the same distribution, even with truth supplied freely. The argument persists under arbitrarily many independent sources and histories. Yet $D^2=1$ on 6 of 32 even strings and 8 of 32 odd strings. Both laws have zero contrast. A common positive thinning probability would distinguish them. This also proves that under uniform bits an exact simulator needs all six votes with probability at least $\rho/16$, by coupling the first five adaptive votes identically. The impossibility concerns the ternary distribution. It leaves estimation of the mean with fewer calls possible.

## Sharp variance frontier under a mixed-traffic cap

Assume iid arrivals from an arbitrary joint law, with at least two valid answers allowed. For each arrival choose a live triple before seeing its votes. The fraction of assignments to mixed triples is at most $c$, where $0<c\le1$. Design probabilities may depend on past arrivals. The lower bound needs only that the expected fraction at its null is capped. There is no handoff cap, auxiliary information or price constraint. The result is the minimax variance $V(c)/n$ over estimators unbiased on every law for fixed $n$ and the corresponding regular local variance coefficient at the worst null. It does not give minimax power.

Let $x_*$ be the unique positive root of $81+54x-108x^2-142x^3-45x^4=0$. Define

$$
\begin{aligned}
m_*&=1-\frac{8}{17+18x_*+5x_*^2}=0.753648828814\ldots,\\
m&=\min(c,m_*),\quad e=1-m,\\
x&=\max\{0,(\sqrt{40/e-4}-9)/5\},\\
a&=x/m,\qquad b=(6-3ea)/(9+m),\\
V(c)&=1/m+ea^2 .
\end{aligned}
$$

| Cap $c$ | Mixed mass $m$ | $a$ | $b$ | $V(c)$ |
|---:|---:|---:|---:|---:|
| 0.05 | 0.05 | 0 | 0.66298 | 20 |
| 1/3 | 1/3 | 0 | 0.64286 | 3 |
| 1/2 | 1/2 | 0 | 0.63158 | 2 |
| 9/17 | 9/17 | 0 | 0.62963 | 17/9 |
| 0.60 | 0.60 | 0.26599 | 0.59175 | 1.69497 |
| 0.70 | 0.70 | 0.67785 | 0.55566 | 1.56642 |
| 1 | 0.75365 | 0.95124 | 0.54308 | 1.54979 |

In particular the simple zero-on-release weighting already attains the optimum for $c\le1/2$. Its second moment is at most $1/c$. The controls extend this $1/c$ frontier to $9/17$. At zero permitted mixed traffic there is no universally unbiased estimator.

### Upper bound

Assign endpoint probabilities $e/2$ each, and $m/6$ to each of $O_iO_{i+1}N_i$ and $N_iN_{i+1}O_i$ for $i=0,1,2$ modulo three. Uniform allocation of $m$ over all 18 mixed triples also works. On release take $+a$ for new, $-a$ for old, $+b$ for a new-majority hybrid and $-b$ for old-majority. Use the residual score above on handoff.

For both endpoints releasing distinct answers, $r=0$ and the second moment is at most $ea^2+1/m$. Identical consensuses give $ea^2+mb^2$. When neither endpoint releases, at most one pair per side is valid and equal, so the overall release probability $u$ is at most $m/3$. The second moment is at most $b^2u/(1-u)$.

For one endpoint releasing, take it to be new by symmetry. Let $k$ count old votes matching that answer, and $s$ be the release part of the second moment.

| $k$ | $q$ | $r$ | $s$ |
|---:|---:|---:|---:|
| 0 | $(1+m)/2$ | $ea/2$ | $ea^2/2$ |
| 1 | $1/2+m/3$ | $ea/2+mb/6$ | $ea^2/2+mb^2/6$ |
| 2 | $1/2$ | $ea/2+mb/6$ | $ea^2/2+mb^2/2$ |

Here $0\le r\le1/2$, since $2(1-r_2)=3b$ and $1/3\le b\le2/3$. For $x>0$ the latter follows by writing $b=3(x+1)/[m(5x+9)]$ with $x\le x_*<1$ and $b=(6-3ea)/(9+m)$. The worst sign is $D=1$. The $k=2$ case dominates $k=1$ immediately. For $k=0$ the difference from the $k=2$ maximum is $4m(9+m)b^2/[9(1+m)]$. Consequently the only competing maximum is

$$
V_T=\tfrac12\{ea^2+(9+m)b^2\}.
$$

For $m\le9/17$ this is $18/(9+m)\le1/m$. For larger $m$ the equation $V_T=1/m+ea^2$ reduces to $e(17+18x+5x^2)=8$, as used above. All other cases are bounded by $V(c)$. Subtract $\Delta^2$ from the per-arrival second moment to obtain a variance bound.

### Lower bound

Take a symmetric null on two types of binary rows. For each type use equal probability for the indicated row and its old/new swap, and uniformly flip both token names including the truth. Randomize the dissenter position within its endpoint. Before flipping, truth is 0.

| Type | Old | New | Mass | Latent log derivative $S$ |
|---|---|---|---:|---:|
| C | 000 | 111 | $w$ | $zD$ |
| T | 011 | 111 | $1-w$ | $tD$ |

Set $z=1/m,\ t=3b,\ w=(t-a)/(t+a)$. These are valid masses. For $x>0$, $w=(9-5x^2)/(9+18x+5x^2)$, and for $x=0$ it is one. Tilt the null by $1+\theta S$ near zero.

A handoff reveals $S$. A released endpoint reveals a conditional mean of $S$ equal to $\pm t(1-w)/(1+w)=\pm a$. A released mixed triple has only type T, with conditional mean $\pm t/3=\pm b$ whenever this event is possible. The signs are those of the upper-bound score. On C handoffs that score is $zD$, and on T handoffs it is $tD$. Thus the upper-bound score equals the likelihood score in every positive-mass cell. The two arm information values are

$$
I_E=\frac{1-w}{1+w}t^2,\qquad
I_M=wz^2+(1-w)\frac59t^2.
$$

Their weighted average $e I_E+m I_M$ equals $V(c)$ since every positive-mass row attains the upper bound. Likewise $\Delta'=E[DS]=V(c)$ by differentiating unbiasedness of the displayed score. For $x=0$, $I_M>I_E=0$. Otherwise

$$
I_M-I_E=
\frac{z^2(81+54x-108x^2-142x^3-45x^4)}
{(9+18x+5x^2)(5x+9)}\ge0 .
$$

Equality holds at $m_*$. Thus any design respecting the cap has total information at most $n V(c)$, since conditional scores are orthogonal over independent arrivals. The covariance of any unbiased estimate with the full log derivative is $V(c)$. Cauchy–Schwarz yields variance at least $V(c)/n$. For regular local bounds requiring interior laws, dilute the displayed null and tangent by an arbitrarily small fixed full-support symmetric contamination. The information cannot increase under this parameter-independent mixture and the derivative tends to the stated limit.

## A four-vote certificate for the unrestricted optimum

At $m=m_*$ one deferred response suffices on every handoff and none is needed on releases. This result concerns the mean and worst-case variance. It gives no universal reconstruction of the ternary paired distribution. Use all 20 live triples with the probabilities above. The fourth role can be chosen before the review answer is available.

| Observed live handoff | Fourth role |
|---|---|
| Endpoint | Uniform among the three roles on the other side |
| Mixed, majority-side pair agrees on a valid answer | Uniform among the two remaining minority-side roles |
| Mixed, other | Remaining majority-side role with probability $1/6$, each remaining minority-side role with probability $5/12$ |

Here majority and minority describe the live **role counts**, irrespective of their answers. On handoff, map the correct answer to 0. Give each invalid vote a distinct fresh wrong symbol. This preserves all possible valid agreements. Form a code from two blocks of values. On an endpoint the blocks are the live triple and the one shadow response, with prefix `E`. On a mixed triple the blocks are the live majority pair and the live singleton together with the shadow response. Use prefix `A` if the extra voter belongs to the majority side, `B` otherwise. Permute within blocks, number wrong names 1, 2, ... by first appearance, and choose the lexicographically least resulting string. A live release has bare prefix `E` for endpoints or `M` for mixed arms. No answer or shadow is accessed on releases.

For each code the [table `FOUR`](completion_referee.py) gives rational coefficients $(c_0,c_1,c_2)$. Write $A=ea,\ B=mb$. The score is

$$
\sigma\frac{c_0+c_1 A+c_2 B}{p},\qquad
p=\begin{cases}e&\text{endpoint},\\m&\text{mixed},\end{cases}
\quad
\sigma=\begin{cases}+1&\text{old majority},\\-1&\text{new majority}.\end{cases}
$$

The bare prefixes have numerators $-A$ and $-B$, yielding the same release values as the full completion estimator. I obtained the table by imposing linear unbiasedness and equality with the lower-bound scores on the hard observations, then searching the remaining coefficients to control the second moment. I rounded free values and eliminated the remaining linear constraints over the rationals. The search is dispensable for verification.

**Finite certificate.** The checker enumerates all 3,263 possible six-vote patterns after fixing truth to 0 and renaming valid wrong answers. For the two arm families separately it uses weights out of 216. Each endpoint has weight 108 and each mixed arm has weight 12 before choosing the extra role. With these integer weights the sum of signed coefficient triples across both families is *exactly* $(216D,0,0)$ on every row. Therefore the estimator is unbiased, independently of numerical root solving.

For $D\ne0$ with either one dissenter or conflicting unanimous releases, every handoff agrees with the full completion estimator. On single-dissenter rows the unsigned numerators, after accounting for orientation and $D$, are $et=2-A-10B/3$ for endpoints and $mt=3B$ for mixed arms. On conflicts the mixed numerator is $mz=1$. These rows attain $V(1)$. For all remaining rows the checker brackets the root strictly between $716901579/10^9$ and $716901580/10^9$ by evaluating the polynomial over the rationals. It propagates these endpoints to enclose $e,m,A,B$. Each squared term after assignment weighting is bounded using the largest absolute numerator at the four rectangle corners, divided after squaring by a lower bound on $p$. Rational summation gives a second moment below 1.546 on every remaining row, while $V(1)>1.549$. Thus the upper bound holds with one deferred vote and matches the lower bound for full completion.

### Replay interface

The following signatures are in [the checker](completion_referee.py). Global roles 0, 1, 2 are old and 3, 4, 5 new. Pass the actual live votes in the same order as their role tuple. Any simultaneous permutation is valid. Tokens are integers, negative for invalid. The truth must be a valid token. Exchanging endpoints reverses the sign.

```python
from studies.escalation_audit.reviews import completion_referee as cr

live_probabilities = cr.four_assignment()  # {sorted tuple of role IDs: float}
arm, live = (3, 0, 1), (7, 4, 4)
shadow_probabilities = cr.four_choices(arm, live)  # {role ID: Fraction}
if shadow_probabilities:
    # Here roles 4 and 5 each have probability 1/2. Suppose 5 was drawn.
    score = cr.four_score(arm, live, shadow_role=5, shadow_vote=7, truth=4)
else:
    score = cr.four_score(arm, live)
```

The numerical interface evaluates the score at double precision and checks the absolute conditional-mean residual below $10^{-13}$ on all patterns. The proof uses rational identities and enclosures. The tests also check all six live orderings, relabel votes and roles, exchange old and new, and reject leaked release answers and illegal or missing shadow observations.

For fixed live quotas on independent source clusters, form arm-specific totals with the **ideal** arm probability times the score, then sum arm means as in [the protocol](../contest.md). If the secondary draws are independent per item, integrate the conditional means for the ordinary between-cluster assignment formula. Add the conditional randomization variance of the shadow draws. More explicitly, for $G$ groups and $N$ items let $p_j$ be the ideal arm weight, $n_j$ the realized quota and $Z_{ji}$ the score for item $i$ conditional on live assignment $j$. The extra variance is

$$
\sum_j\frac{(p_jG/N)^2}{G n_j}
  \sum_{g=1}^G\sum_{i\in g}\operatorname{Var}_{\rm shadow}(Z_{ji}).
$$

Shared shadow randomization within groups requires the variance of the group sum instead. Rounding the live weights and treating the unweighted grand mean as exactly unbiased can change the contrast. Averaging scores over unqueried shadow alternatives in an actual estimator would change the information budget.

## A limit for bounded scores

Even full completion cannot lower the optimal uniform amplitude of a one-arrival unbiased score below

$$
L(c)=\max\{1/c,4/3\}.
$$

The conflict-only experiment gives $1/c$ by changing the truth on fixed conflicting endpoints. For the other bound, use C mass $1/4$ and T mass $3/4$ in the two-type null and tilt by $1+\theta D$. The derivative of $\Delta$ is one. At every live endpoint, the completed handoff has probability $3/8$ and reveals $D$. A release has conditional mean of $D$ of magnitude $3/5$. On every mixed triple a completed handoff has probability $5/8$ and a release gives magnitude $1/3$. In both cases $E|E[D\mid\text{observed log}]|=3/4$. A score bounded in absolute value by $L$ can have derivative at most $3L/4$.

Conversely take [the strict eight-arm signs](minimax_referee.md), split $m=\min(c,3/4)$ equally over the six mixed arms, and split the rest equally over endpoints. Multiply the mixed signs by $1/m$ and the endpoint signs by $1/[3(1-m)]$. Every sign has coefficient $1/6$ after allocation weighting, so the score is unbiased and attains $L(c)$. Randomized rounding to $\pm L(c)$ preserves the mean. This result limits a uniform binary reduction. The four-vote variance improvement instead uses unequal score magnitudes.

## Benchmarks, endpoint-only service and costs

For $c\le1/3$ the strict three-vote score already reaches $1/c$. In [the pair notation](sparse_referee.md) take $F=1/4,G=1$ on pairs lacking valid agreement, with the usual valid-pair error otherwise. Use endpoint mass $1-c$, mixed mass $c$, zero endpoint center and mixed center $1/2$. If $h_E$ denotes the mean endpoint handoff probability, the endpoint second moment before allocation scaling is at most $h_E/4$. A mixed majority pair lacks valid agreement with probability at least $2h_E/3$, and on this event $(T-1/2)^2=1/16$. Otherwise it is $1/4$. Thus the signed score with the usual factors $2/(1-c),2/c$ has second moment at most $1/c+h_E[1/(1-c)-1/(2c)]\le1/c$. The conflict-only submodel supplies the lower bound. This independently checks the lead's proposed strict comparison.

**Endpoint-only live service.** On a fair endpoint assignment, complete the other endpoint only on handoff. Cases with at least one handoff have $q=1/2$ or $1$ and their unconditional law is recovered by weighting completed cases by $1/q$. Let $d$ be their contribution to $\Delta$. On the remaining mass $M$ both endpoints release. Their answer marginals $o_j,n_j$ there are identified by subtracting contributions on the recovered stratum from each randomized endpoint's observed release marginals. The sharp interval is

$$
[d-C_{\max},d+C_{\max}],\qquad
C_{\max}=M-\max\{0,\max_j(o_j+n_j-M)\}.
$$

This follows by transporting the two margins to minimize diagonal mass. For each singleton the forced diagonal is $(o_j+n_j-M)_+$, positive for at most one token. Every subset of at least two tokens has all tokens available off diagonal, so the singleton bounds suffice by the flow cut criterion. Any conflict can have truth chosen to favor either endpoint. This is a population statement with unrestricted unobserved truths. Equating empirical margins exactly can create infeasible constraints.

If one additional vote is permitted on old releases, observe $N_0$ there. The actual conflict mass equals

$$
P(O\text{ releases}, N_0\ne O)-P(N\text{ hands off},O\text{ releases}, N_0\ne O).
$$

The terms are measured on old live assignments and completed new handoffs respectively, each standardized by its live assignment probability. A known random fraction of old releases also works with inverse weighting. The sharper set uses the actual conflict mass instead of $C_{\max}$. This exception buys votes on releases and remains a set without conflict labels.

**Price and transport.** With handoff rate $h$, full completion costs $3+3h$ model votes in expectation and the four-vote score costs $3+h$. Both use $h$ routine reviews per arrival. The unrestricted variance ratio to strict three-vote minimax is about 0.872. Multiplying the two unrestricted guarantees by expected model votes puts the nominal crossover at roughly 14.7% handoffs for full completion and 44.1% with one shadow. This comparison ignores task-specific efficiency, different handoff rates and review prices. The release controls add dispersion even on a population of identical correct votes. Always compare the sparse score as well. For its computation a shadow endpoint with a known invalid, correct or internally disagreeing vote pattern cannot issue a wrong consensus. If both endpoints are ruled out, stop early and return zero. This early exit does not automatically preserve the centered estimator.

Delayed responses must have the same joint law as isolated live votes, including their relation to truth. Revealing the incident, triggering a different decoding policy, silently dropping late calls or steering the reviewer toward a candidate can break the identities. Count every routine review, every extra response and live errors. There is no safety guarantee from a variance bound. Shared group assignments and fixed quotas need separate randomization inference.

## Reproduction

Run `artifacts/reviewer/expansion/venv/bin/python studies/escalation_audit/reviews/completion_referee.py` from the repository root. The [standard-library checker](completion_referee.py) enumerates 3,263 six-vote rows up to relabeling wrong answers, including invalids. It checks the two full-completion allocations, the complementary pair, the extra-vote identity, the 24 resulting distinct moment profiles, and individual likelihood cells on every triple at 1,003 cap values. It separately checks all 57 cells of the four-vote rule, exact rational cancellation, the rational variance certificate and the public scoring interface.
