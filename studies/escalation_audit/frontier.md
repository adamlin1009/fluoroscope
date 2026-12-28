# How much does a low escalation rate buy?

**EA1 research result, derived before the turnover replay.** This extension has a stronger, measurable premise than the [unrestricted limit](reviews/efficiency.md). It describes both the best worst-case variance of unbiased estimates and the local precision limit of regular estimates. It does not turn a small observed fraction of disagreements into a performance guarantee. We have no priority guarantee for the result.

## Experiment and statement

Let six categorical responses and the correct answer have an unrestricted common law. There are at least three valid answers. Invalid responses are allowed. Old and new use the first and last three roles. Only an entirely valid unanimous panel releases. The logged observation consists of the chosen subset, its votes, and the truth exactly when the subset escalates. A design queries at most three distinct roles per independent arrival, chosen before observing the current responses. Conditional on the past it may randomize its choice. There is no informative extra measurement on an automatic release.

Suppose **each possible triple** has probability of escalation at most $h$. We fix the design problem by arrival count. An average budget for human labels or pricing different models differently defines another problem. For regular estimation of $\Delta=W_N-W_O$ the minimum worst-case asymptotic variance coefficient $n\operatorname{Var}(\hat\Delta)$ is
\[
V_*(h)=4\left[A\sqrt{e(1-e)}+v\sqrt{e/(1-e)}\right]^2.
\]

Clamp $h$ above at $5/6$. At $h=0$ the estimand vanishes, since overlapping triples always agree. Otherwise the following scalar construction defines the parameters.

1. For $0<e\le r=\min(h,1/2)$, set
\[
 v^2 = \frac{h/4-e/6}{e/(1-e)-2e/3-e^2/[9(1-h)]},\quad
 t=\frac{ev}{3(1-h)},\quad c=\frac34-\frac t2-v,\quad A=\frac{1+2c}{3}.
\]
2. Define $d(e)=A(1-2e)-2(1-e)(1/4-v^2)/(3v)$. Use $e=r$ if $d(r)\ge0$. Otherwise take a zero with $v\le1/2$.
3. A solution exists. The denominator of $v^2$ is positive and increases in $e$ since $1/(1-e)^2-2/3-2e/[9(1-h)]>0$. At $r$, $3/44\le v^2\le1/4$, by substitution in the two ranges of $h$. Starting at $v=1/2$ gives $d\ge0$. Continuity suffices. Throughout this interval $1/4<v\le1/2$, $0<t\le v$ and $0\le c\le1/2$.

When $e=h$ the result simplifies to
\[
 V_*(h)=\frac{h}{9}\left(5\sqrt{1-h}+\sqrt{1+5h/3}\right)^2.
\]
In particular $V_*(h)/h\to4$ for rare escalation. At and above $5/6$ it is $16/9$. For orientation, $h=.05,.20,.50$ give 0.1943, 0.7036 and 1.3777. These are unit-scale coefficients. Multiply $V_*$ by roughly $7.85/\delta^2$ for a two-sided 5%, 80% local-normal planning approximation at shift $\delta$. This is not an exact power certificate.

## Attainment

Use two endpoint triples and all 18 triples with one or two old voters. Put total probability
\[
 p=\frac{A\sqrt{e(1-e)}}{A\sqrt{e(1-e)}+v\sqrt{e/(1-e)}}
\]
on endpoints. Balance both endpoints, both mixed orientations and all identities within each orientation. For the large-sample version fix quotas asymptotically at these proportions. Let $F$ on a pair equal its shared error if the pair agrees on a valid answer, otherwise $c$. Define $G$ similarly with constant $1/2+t$. The three signed terms below have a corresponding fourth term from reversing the panels.

* On the old panel use the mean of the three $F$ values **times the escalation indicator**. Reverse sign on new.
* On two old votes $i,j$ and one new vote $k$, use $(G_{ik}+G_{jk})/2-F_{ij}$. On two new votes use its negative after interchanging the two groups. Both mixed terms vanish on release.
* Sum the four stratum means, averaging over identities. Each cross pair cancels. The same-panel pairs cancel with the endpoint terms except on releases, leaving exactly $\Delta$. This uses stable pair scores, not independent errors. On an eight-arm support the [reverse-cycle construction](reviews/sparse_referee.md) also balances both cross edges.

Write $x$ and $m$ for the actual endpoint and mixed escalation probabilities averaged over both orientations. The unsigned endpoint term lies in $[0,A]$ and vanishes off escalation. Its stratum variance averaged across endpoints is at most $A^2 x(1-x)$ for $x\le1/2$ and $A^2/4$ thereafter. This follows from $E[T^2]\le A E[T]$, $E[T]\le Ax$ and concavity.

Center the unsigned mixed term at $t$. Off escalation its square is $t^2$. When the same-side pair agrees on a valid answer, escalation gives absolute centered magnitude $1/2$. When the pair disagrees or contains invalidity we have escalation, and the centered value lies between $v-1/2$ and $v$. Indeed the third vote can agree with at most one valid vote. At least two of the three pairs are in this latter class whenever the corresponding endpoint escalates. This remains true with invalid votes. The mean within-arm mixed variance is thus at most
\[
 t^2(1-h)+h/4-\frac23(1/4-v^2)x .
\]
We used $m\le h$ and $t\le1/2$. Within-stratum variances cannot exceed the second moments about the displayed centers.

Divide the endpoint variance bound by $p$, the mixed bound by $1-p$, add and multiply by four. As a function of $x$ the bound is concave, decreasing above $1/2$. At $x=e$ its derivative has the sign of $d(e)$. This is the maximum by the construction. The mixed bound there simplifies to $v^2e/(1-e)$, giving the claimed coefficient. The upper bound uses only the two averaged escalation constraints separately. Random unequal group sizes or a single combined escalation constraint require new analysis.

There is a finite-sample version for *universally unbiased* estimators, suggested by the independent referee. Choose iid arms at the displayed probabilities. Return $\pm 2(T_E-eA)/p$ on endpoints and $\pm 2(T_M-t)/(1-p)$ on mixed arms with the unsigned statistics above. Use positive signs for old and old-majority arms. Both constants cancel from the expectation. For an actual average endpoint escalation $x$, $E[(T_E-eA)^2]\le A^2[e^2+(1-2e)x]$ since $e\le1/2$. This is the tangent bound at $x=e$. Combining it with the same mixed bound is affine in $x$, maximized at $e$ or constant by the derivative criterion. Hence the second moment is at most $V_*(h)$ for every allowed law. The mean of $n$ independent scores has variance at most $V_*(h)/n$.

## Lower bound for any regular or universally unbiased competitor

Use truth 0, permute the names of 0, 1 and 2, permute roles independently within each side, and choose the orientation fairly. Let $b=h-2e(1+v)/3$ and $w=2ev/3-e/9$. Define a population by masses on the following orbits. A string gives three votes in order. A derivative is total signed probability flow into the displayed orientation and **out of** its swap before uniform permutations.

| Old / new | Mass | Derivative |
|---|---:|---:|
| 112 / 112 | $e$ | 0 |
| 111 / 222 | $w$ | 0 |
| 000 / 111 | $b$ | $b/(4v)$ |
| 000 / 000 | $1-h-2e/9$ | 0 |
| 111 / 112 | 0 | $-e$ |

All masses are nonnegative, sum to one and give endpoint handoff $e$ and mixed handoff $h$. The last derivative cannot be used at a boundary point directly. Take an arbitrarily small mixture containing full support and enough constant unanimous cases that all handoff constraints have strict slack. Use this derivative only on the interior law and take the limit. For finite alphabets the signed derivative is then dominated. Any zero-mass **observation** in the limit has zero derivative. This last fact is critical.

Directly summing within each signal gives the following likelihood scores. A name permutation conveys no additional information.

| Chosen triple | Signal category | Probability | Score |
|---|---|---:|---:|
| Old | release | $1-e$ | $-e/(1-e)$ |
| Old | escalation | $e$ | 1 |
| Two old | release | $1-h$ | $-e/[3(1-h)]$ |
| Two old | pair correct, different third | $b/2$ | $1/(2v)$ |
| Two old | pair agrees wrong, third correct | $b/2$ | $-1/(2v)$ |
| Two old | pair agrees wrong, third different wrong | $2ev/3$ | $-1/(2v)$ |
| Two old | pair differs, both wrong, third matches one | $2e/3$ | 1 |

New and reverse have opposite scores. Zero-probability categories drop out. Every triple gives the **same information** $I=e/(1-e)$. For the mixed triple it is
\[
 \frac{e^2}{9(1-h)}+\frac{h-2e/3}{4v^2}+\frac{2e}{3}=I.
\]
Any smaller observation can be produced from a triple containing those roles, since a disagreement or invalidity persists. Conditional information adds up to at most $nI$ even with past-dependent design. Along this path $\Delta'=2(e+b/(4v))$. The scalar information lower bound for regular estimators is $(\Delta')^2/I$, identical to the upper bound. No assumption that the rival estimator is additive, has symmetric coefficients or uses all 20 triples is needed. For an estimator unbiased on every feasible law, the interior scalar Cramér–Rao inequality gives the same bound divided by $n$ at every finite sample size. This strengthens the variance result, without establishing finite minimax power under the handoff cap. The proof does not rule out a procedure that is more efficient on named real populations or at an isolated point.

[Executable certificate](frontier.py) · [Low-handoff derivation](reviews/sparse_referee.md) · [Independent challenge](reviews/frontier_referee.md) · [Unrestricted finite bound](reviews/minimax_referee.md)

**Provenance.** The independent sparse-score reviewer derived the low-rate branch and its least-favorable direction. The lead derived the general two-rate optimization and an alternative four-orbit witness extending the proof to the unrestricted limit. The factor-of-four asymptote concerns arrivals and unrestricted vote laws. Do not confuse it with a universal price in paid labels.
