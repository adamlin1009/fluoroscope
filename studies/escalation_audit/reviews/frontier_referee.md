# Referee check of the handoff frontier

28 December 2026 UTC. Independent mathematical check for [EA1](../plan.md). I used the proposed formulas and the [unrestricted efficiency calculation](efficiency.md). The [companion program](frontier_referee.py) reads no data.

**Verdict.** The coefficient is sharp. A centered score also attains the exact minimax variance among estimators unbiased on every eligible law, for every positive sample size with independent panel draws. A separate argument gives the first-order minimax mean squared error over arbitrary estimators. None of these statements determines exact directional power at a fixed nonzero shift. The cap must refer to the underlying population. A single average across all 20 panels or an estimate from a development bank changes the problem.

## Precise model

Each independent arrival has a common unrestricted law for the truth and six potential votes, with three distinct old roles and three distinct new roles. At least three valid answer values are possible. Votes can agree, be arbitrarily dependent or be invalid. A policy selects **one panel of one to three roles before seeing this arrival's votes**. A release requires valid unanimity. Only the selected votes and the truth on handoff are observed. In particular, valid agreement of a selected pair hides the truth. Every one of the 20 possible triples must have handoff probability at most the given $h$. No lower bound on invalidity is assumed.

Let $W_O,W_N$ indicate wrong automatic release by each endpoint. Set $D=W_N-W_O$ and $\Delta=\mathbb E[D]$. Results are per arrival. Multiply variance coefficients by $10^6$ for estimates per 1,000 arrivals. The upper construction uses independent draws from a fixed design. The lower construction allows any fixed preassignment and even choices based on previous arrivals. Covariates can be constant in a worst case.

**A sharp feasibility constraint.** The plan's shifts of 10 per 1,000 require $h\ge0.0075$. In fact $|\Delta|\le\min(1,4h/3)$. Let $H_O$ indicate old endpoint handoff and $\overline H_M$ be the mean handoff indicator over the nine old-majority mixed triples. Pointwise,
$$
 D\le\overline H_M+H_O/3.
$$
Only $D=1$ needs checking. If the old endpoint releases correctly, every old-majority mixed panel disagrees with the new endpoint's wrong answer. If the old endpoint hands off, at least two of its three pairs are unequal or invalid, so $\overline H_M\ge2/3$. Take expectations and reverse the groups for the other sign. To attain the bound take $u=\min(h,3/4)$, truth 0, mass $u$ on old 112 and new 111 with uniform old role permutations, mass $u/3$ on old 000 and new 111, and the rest on all correct agreement. Old and new endpoint handoff rates are $u,0$, mixed handoff rates are $u,2u/3$, and $\Delta=4u/3$.

## Existence and the switch

First take $0<h\le5/6$ and $0<e\le U=\min(h,1/2)$. Define
$$
 v^2=\frac{h/4-e/6}{e/(1-e)-2e/3-e^2/[9(1-h)]},\qquad
 t=\frac{ev}{3(1-h)},\quad c=\frac34-\frac t2-v,\quad A=\frac{1+2c}{3},
$$
with positive $v$. Use $e=U$ if
$$
 L=A(1-2e)-\frac{2(1-e)(1/4-v^2)}{3v}\ge0
$$
there. Otherwise use the zero of $L$ with $v\le1/2$.

Here is a way to check that the rule is well defined. The denominator of $v^2$ starts at zero and has derivative at least $1+2e-2/3-4e/3>0$. The numerator is positive and decreasing. Thus $v$ decreases from infinity. At $e=U$, for $h\le1/2$ its square is $3(1-h)/[4(3+5h)]$. For $h\ge1/2$ the value at $U=1/2$ increases with $h$, reaching $1/4$ at $5/6$. Consequently $3/44\le v(U)^2\le1/4$.

Put $k=1/[3(1-h)]\le2$. In the allowable region $1/4<v\le1/2$, write
$$
 6vL=5v(1-2e)+ev^2[4-2k(1-2e)]-(1-e).
$$
The partial derivative in $v$ is positive and the partial derivative in $e$ is at most $1-10v+8v^2<0$. As $e$ increases along the curve this expression decreases strictly. It is nonnegative where $v=1/2$. This proves existence and uniqueness in the root case. Also $0<t\le1/2$, $0\le c\le A\le1$. At $U=1/2$ the endpoint test can pass only with $v=1/2$, hence $L=0$. A strictly positive $L$ always means $e=h$.

For $h\le1/2$, substituting $e=h$ in $6vL$ gives a strictly decreasing function because $v(h,h)$ decreases, $k$ increases and the partial derivative in $k$ is nonpositive. The switch is at $h=0.336780982848697125\ldots$. Bisection on the sign of $L$ can safely treat any trial $v>1/2$ as a signal to increase $e$.

## Upper bound, including finite sample sizes

On a valid equal pair set both $F$ and $G$ to the indicator that the answer is wrong. On every other pair take $F=c$ and $G=1/2+t$. Let $H$ indicate handoff of the particular observed panel. For an endpoint and a mixed panel respectively use the unsigned scores
$$
 E=H\cdot\operatorname{avg}_{i<j} F(x_i,x_j),\qquad
 M=H\left[\frac{G(a,z)+G(b,z)}{2}-F(a,b)\right].
$$
Here $a,b$ are the two votes from the same group and $z$ is the other vote. Return zero for either score on a release, before reading a label. Unsigned here refers to group orientation. In particular $M$ can be negative.

Choose either endpoint with probability $p/2$ each and each of the 18 mixed triples with probability $(1-p)/18$, with
$$
 p=\frac{A(1-e)}{A(1-e)+v},\qquad
 K=4\left(A\sqrt{e(1-e)}+v\sqrt{\frac e{1-e}}\right)^2.
$$
Use $s=+1$ for an old majority and $s=-1$ for a new majority, including endpoints. The observation entering the ordinary sample mean is
$$
 Z=\begin{cases}
 2s(E-eA)/p & \text{endpoint},\\
 2s(M-t)/(1-p) & \text{mixed}.
 \end{cases}
$$
Keep the center subtraction even on a release. Conditional on the full row, the centers cancel across orientations. The endpoint score equals the mean of the three conceptual $F$ values minus its wrong-release indicator. The mixed bracket is already zero on release. Averaging it over the nine mixed triples of one orientation subtracts exactly that orientation's mean $F$ and adds the mean of the nine cross-group $G$ values. Thus $\mathbb E[Z\mid\text{row}]=D$ with the claimed sign. No random arm-count denominator is needed.

On handoff the endpoint score is one of $c,2c/3,A$. Therefore
$$
 (E-eA)^2\le A^2[e^2+(1-2e)H].
$$
For the mixed arm a release gives $M-t=-t$. On handoff with a valid equal majority pair, $M-t=\pm1/2$. With an unequal or invalid majority pair, there can be at most one valid cross match. The three possibilities for $M-t$ are $v-1/4+t/2,\ v-1/2,\ v$, all bounded by $v$ in absolute value. An unequal or invalid majority pair forces mixed handoff. Its probability in a uniform draw of the majority pair is at least two thirds of that endpoint's handoff probability, since a failed endpoint has at most one valid equal pair.

Writing $q$ for the mean of the two endpoint handoff probabilities gives
$$
 \frac{\mathbb E[Z^2]}4\le
 \frac{A^2[e^2+(1-2e)q]}p+
 \frac{(1-h)t^2+h/4-(2q/3)(1/4-v^2)}{1-p}.
$$
The right side is affine in $q$ with slope $AL/p$. The choice of $e$ ensures either zero slope or a positive slope with $e=h\ge q$. Substitution of $q=e$ therefore bounds the expression from above. The second numerator then simplifies to $v^2e/(1-e)$ by the defining equation for $v^2$. It follows that
$$
 \operatorname{Var}(\overline Z)\le (K-\Delta^2)/n.
$$
For $h\ge5/6$ use the parameters at $5/6$. Then $e=v=t=1/2$, $c=0$, $p=1/4$ and $K=16/9$. The term involving $h$ is constant. For $h=0$ all six votes agree validly almost surely and $\Delta=0$.

With deterministic arm counts the sum of signed stratum means has the same first-order upper guarantee at limiting fractions. Counts rounded to integers do not inherit this exact finite-$n$ calculation.

The proof only uses separate caps on the mean of the 18 mixed rates and on $q$. When $L=0$ even the cap on $q$ drops out. The same lower examples remain feasible under these relaxations, so the coefficient is unchanged.

## Lower bound without assuming symmetry of the design

Use truth 0, permute roles independently within each group and apply a common uniform permutation to all three answer names and the truth. Set
$$
 b=h-2e(1+v)/3,\quad w=2ev/3-e/9,\quad r=1-h-2e/9.
$$
The table gives the **unconditional** probability and signed derivative on each orientation, before the permutations. Use the $5/6$ parameters again for larger caps.

| Old | New | Mass | Derivative |
|---|---|---:|---:|
| 112 | 112 | $e$ | $0$ |
| 111 | 222 | $w$ | $0$ |
| 000 | 111 | $b/2$ | $b/(4v)$ |
| 111 | 000 | $b/2$ | $-b/(4v)$ |
| 000 | 000 | $r$ | $0$ |
| 111 | 112 | $0$ | $-e$ |
| 112 | 111 | $0$ | $e$ |

These masses sum to one. The bounds above give $w>0$, $b\ge0$ and $r\ge1/18$. The baseline contrast vanishes and its derivative is
$$
 d=b/(2v)+2e=2e[A+v/(1-e)].
$$
The second equality follows by substituting the equation defining $v^2$.

The table below is the induced signal law for any old endpoint or old-majority mixed triple. For the new-majority counterpart the derivatives reverse. Within a row every individual signal with its names, ordering and visible truth has the same ratio of derivative to mass. This last condition matters because grouping cells could otherwise hide information.

| Triple | Observed event | Mass | Derivative |
|---|---|---:|---:|
| Endpoint | Release | $1-e$ | $-e$ |
| Endpoint | Split, all wrong | $e$ | $e$ |
| Mixed | Release | $1-h$ | $-e/3$ |
| Mixed | Pair correct, singleton wrong | $b/2$ | $b/(4v)$ |
| Mixed | Equal wrong pair, singleton correct | $b/2$ | $-b/(4v)$ |
| Mixed | Equal wrong pair, singleton different and wrong | $2ev/3$ | $-e/3$ |
| Mixed | Two different wrong votes in the pair | $2e/3$ | $2e/3$ |

For example, on the first latent row the mixed release probability is $2/9$ and the equal wrong pair with different wrong singleton has probability $1/9$. The last two latent orientations release on an old-majority mixed panel with probabilities $2/3$ and $1/3$. Their derivatives combine to $-e/3$ on that event. A pair split in the first or last latent row matches the singleton in either position equally often. Relabeling makes all remaining choices of names within each event equiprobable.

Every endpoint has limiting Fisher information $I=e/(1-e)$. For each mixed triple the information is
$$
 \frac{h-2e/3}{4v^2}+\frac{2e}{3}+\frac{e^2}{9(1-h)}
 =\frac e{1-e}.
$$
A routine pair or singleton can be read off a containing triple, since handoff of the subset implies handoff of the triple. Conditional expectation of the score under coarsening cannot increase information. This proves the upper limit on information for every allowed action, with $d^2/I=K$.

### The zero-mass issue is real

The displayed signed direction $T$ does **not** define a two-sided path through the displayed baseline $P_0$. Two latent masses are zero and caps can be active. To repair both problems, let $Q$ put most of its weight on universally correct agreement and a sufficiently small positive weight on a full-support law of the finite states. Every cap is strict under $Q$. Use
$$
 P_{\epsilon,\theta}=(1-\epsilon)P_0+\epsilon Q+\theta T.
$$
For fixed $\epsilon>0$, sufficiently small positive and negative $\theta$ are feasible. One can take $Q$ symmetric so the contrast at the center stays zero. All observable cells with a nonzero derivative have baseline support. At the new center the information of any panel is therefore at most $I/(1-\epsilon)$, while the contrast derivative stays $d$. There is no requirement to distinguish the latent zero-mass orientations in the logs.

For any fixed policy the total likelihood score is the sum of mean-zero conditional scores. Assignment probabilities given past logs are fixed by the policy and add no derivative. The $n$-arrival information is bounded by $nI/(1-\epsilon)$. For a universally unbiased estimator, differentiating its expectation and applying Cauchy–Schwarz gives $n\operatorname{Var}(\widehat\Delta)\ge(1-\epsilon)K$ at that center. Taking the supremum and then letting $\epsilon$ decrease to zero proves exact finite-sample minimax variance for that class. For regular asymptotically linear estimates with fixed limiting fractions the identical inequality follows from the influence-function covariance with this submodel score. The ordinary regular parametric information bound also applies to fixed designs at each interior center. No boundary regularity assumption is needed.

For arbitrary estimators one can avoid pointwise regularity altogether when the criterion is **first-order worst-case mean squared error**. Fix $\epsilon$ and a feasible interval $[-s,s]$. Use density $\pi(\theta)=15(s^2-\theta^2)^2/(16s^5)$ there. Its score has second moment $10/s^2$. Integration by parts, using zero density at the endpoints, gives
$$
 \mathbb E[(\widehat\Delta-\Delta)(\partial_\theta\log\mathcal L+\pi'/\pi)]=d
$$
under the joint prior and experiment. The prior and likelihood scores are orthogonal. If $I_*$ is the maximum one-panel information over the interval and actions, worst-case mean squared error is at least $d^2/(nI_*+10/s^2)$. Let $n$ go to infinity after multiplying by $n$, then $s$ decrease to zero, then $\epsilon$ decrease to zero. Together with the centered estimator this proves the limiting minimax coefficient $K$.

At finite $n$ allowing bias strictly improves the worst-case mean squared error for $h>0$. Multiplying $\overline Z$ by $\sqrt n/(\sqrt n+1)$ gives an upper bound $K/(\sqrt n+1)^2$, since its squared bias cancels the term in $\Delta^2$ in the variance bound. The constant zero estimate also gives a bound $\min(1,4h/3)^2$. Neither argument establishes the exact finite-sample optimum for this larger class.

## Attempts to break the claim

* **An average cap.** At $h=1/2$ take a random orientation of $000/111$ with probability $5/9$ and otherwise $000/000$, truth 0. The mean handoff rate under uniform selection among all 20 triples is exactly $1/2$. Each mixed triple has probability $5/9$. The centered estimator has coefficient $1.474411034239$, above $K=1.377713384451$. This defeats the proposed guarantee under that weaker cap.
* **Additional labels.** At $h=0.1$, including the truth on agreeing old pairs gives information at least $0.155555555060$ on this path, using only whether the pair is correct, equal wrong, or split. The routine triple limit is $0.111111111111$. The lower proof therefore cannot cover deliberate abstention to force labels on agreeing pairs. This observation alone does not establish a different optimum for that enlarged experiment.
* **Testing and exactness.** The submodel is local. Its feasible interval can shrink with $\epsilon$. Equality of scalar information across triples does not imply that their finite experiments simulate one another. In particular, the local calculation cannot certify an exact smallest $n$ for the plan's directional gate.
* **Applicability.** A fixed replay bank, assignment-dependent voting, repeated sources, an estimated cap, selective missing labels or an alphabet restricted to two valid answers require their own arguments. A uniform per-triple population cap bounds expected reviews under independent assignment. It does not impose a hard realized review budget.

## Independent reproduction

From the repository root with the existing Python 3.12 environment, run

~~~sh
uv run --offline --no-sync python -B studies/escalation_audit/reviews/frontier_referee.py
~~~

The integer checks cover all 3,263 equality patterns of six votes relative to truth and invalidity, allowing up to six distinct wrong answers. They verify the signed identity as a polynomial in the two free pair constants. The lower check enumerates all 636 fully named routine triple signals on the witness, including the derivative-only latent orientations. Arithmetic checks at 90 decimal digits cover 1,009 caps including both sides of the switch, $1/2$ and $5/6$. The grid is a numerical cross-check. The inequalities above establish the continuum claim.

| Cap $h$ | Endpoint rate $e$ of witness | Endpoint allocation $p$ | $K$ |
|---:|---:|---:|---:|
| 0.01 | 0.010000 | 0.502726 | 0.039777 |
| 0.10 | 0.100000 | 0.523063 | 0.376818 |
| 0.40 | 0.368326 | 0.508148 | 1.191562 |
| 0.50 | 0.406891 | 0.451055 | 1.377713 |
| 0.75 | 0.475128 | 0.318710 | 1.730943 |
| $5/6$ or greater | 0.500000 | 0.250000 | 1.777778 |
