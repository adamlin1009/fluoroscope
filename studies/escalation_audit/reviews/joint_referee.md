# When both handoffs and mixed deployments are limited

Independent EA1 mathematical review, 28 December 2026 UTC. [Executable checks](joint_referee.py) use only constructed equality patterns.

At **5% maximum handoff on every triple and 10% maximum mixed assignments**, the sharp variance coefficient is **0.5**. Assign 45% to each endpoint and split the remaining 10% equally across the 18 mixed triples. The sample mean of the score below has variance at most $0.5/n$. The handoff cap here is a population assumption. It gives neither a hard limit on the number of reviews nor a finite directional power guarantee.

The separate frontiers cannot simply be combined by taking a maximum. Imposing the handoff cap shrinks the population class, while imposing the mixed cap shrinks the design class. At $(h,m)=(.05,.25)$ even the valid lower bound $\max\{V_*(h),h/m\}=.20$ is strictly too small. The joint optimum is $0.211711$ to six decimals. Reoptimizing a common score on all unequal pairs also misses it.

## Model and results

Use the [strict observation rule](../frontier.md). Independent arrivals have a common law for six possibly dependent categorical votes and a truth, with at least three valid answer names. Only the selected votes and the truth on disagreement or invalidity are observed. Let $D$ be new minus old wrong automatic releases and $\Delta=E D$. Choose one panel of at most three roles before seeing the current votes. Every triple has population handoff probability at most $h$. Under every eligible law, the expected count of assignments containing both sides is at most $nm$. Choices may use past logs.

Write $K(h,m)/n$ for the minimum worst-case variance over universally unbiased estimators. The same $K$ is the limiting minimax coefficient of mean squared error allowing arbitrary bias. The attaining independent design even respects the mixed probability limit conditional on the past. With a hard maximum of $L$ mixed assignments use $m=L/n$ and the [randomized count argument](exposure_referee.md#two-consequences).

* If $h=0$, $K=0$. If $m=0<h$, identification fails. If $h=1$, use the [exposure-only result](exposure_referee.md).
* For $0<h<1$ and $0<m\le9/41$, **$K=h/m$**. For larger $m$ that bound is strict.
* For $m\ge r_B(h)$, a scalar rule below is sharp, with $3/11\le r_B(h)\le1/3$. Beyond the unconstrained mixed share the result is the [handoff-only coefficient](../frontier.md).
* A small convex program gives the exact answer everywhere, including the intervening interval. It uses the actual alphabet if fixed. The uniform problem allowing all alphabets needs just six score parameters, two handoff prices, one intercept and the mixed share.

For $0<h\le(37-\sqrt{601})/64$, including the 5% example, the second range has a closed form. Set
$$
 r_B=\frac9{33-25h},\qquad
 r_*=\frac9{3+5h+5\sqrt{3(1-h)(3+5h)}},\qquad r=\min(m,r_*).
$$
Then for $m\ge r_B$,
$$
 K=\frac{h}{3r}+\frac{25h(1-h)}{9-(3+5h)r}.
$$

## Score convention

Draw an endpoint with probability $p=1-r$, a mixed triple with probability $r$. Within each type sample uniformly. Write $s=+1$ for an old majority and $-1$ for a new majority. Use the [pair cancellation identity](../frontier.md#attainment). On a valid agreeing pair both $F,G$ equal the shared error. On all other pairs take $F=c$, $G=1/2+t$. Define $E$ as the endpoint mean of its three $F$ values on handoff, $M=(G_{ik}+G_{jk})/2-F_{ij}$ on a mixed handoff with majority $i,j$. Set both statistics to zero on release. Return $2s(E-a)/p$ or $2s(M-t)/r$, including the center on release. The conditional mean given a full row is $D$. The identity holds with free centers and arbitrary symmetric split-pair values for $F,G$, including different constants according to whether a split contains the truth.

Put $c=3/4-t/2-v$, $A=(1+2c)/3$, $a=eA$ with $1/4\le v\le1/2$ and $0\le t,e\le1/2$. Let $q$ denote average endpoint handoff. The endpoint statistic lies in $[0,A]$ and vanishes on release. A mixed release has squared centered value $t^2$. A valid agreeing majority pair on handoff gives $1/4$. A failing pair gives at most $v^2$, since the singleton can match at most one valid vote. At least two of three pairs fail on endpoint handoff. Thus for one score $Z$,
$$
 \frac{E[Z^2]}4\le
 \frac{A^2[e^2+(1-2e)q]}p+
 \frac{(1-h)t^2+h/4-(2q/3)(1/4-v^2)}r. \tag{1}
$$

## The binding mixed cap at small shares

Take $e=t=0$, $v=1/4$, $A=2/3$, $r=m$. The slope in (1) is $4/(9p)-1/(8r)\le0$ precisely through $9/41$. This gives the upper bound $h/m$.

For the lower bound use truth 0, randomly permute the three answer names including truth, put mass $h/2$ on each orientation of $000/111$ and the remaining mass on $000/000$. Change the first two masses at rates $\pm h/(2m)$. Every pure panel has zero information. A mixed triple has information $h/m^2$, and $\Delta'=h/m$. All caps remain feasible. The information bound gives $K\ge h/m$ at every $m>0$.

**Why the switch is necessary.** The exact program below attains its minimum with a symmetric one-arrival score. Equality in the last lower bound forces $r=m$, zero release scores for both types when $h<1$, and mixed scores $\pm1/r$ on correct versus wrong agreeing pairs with an opposing singleton. Restrict attention to binary votes 0 and 1 with truth 0. Write scores in units $2s/p$ and $2s/r$. Let $v$ be the mixed score for pair $01$ with singleton 1. Rowwise unbiasedness on $111/011$ and $000/011$ forces the endpoint score on $011$ to be $A=(5/2-2v)/3$ and the $01$ score with singleton 0 to be $v-1/2$.

Introduce a small symmetric mass on either of these rows with random role positions. Adjust $000/111$ and $000/000$ to keep mixed handoff exactly $h$. Both have positive mass available, and the endpoint constraint has slack. The two new rows have one failed endpoint and two failed majority pairs on that side. The second moment cannot increase, so both choices require
$$
 \frac{A^2}p\le\frac{2}{3r}
 \left[\frac14-\max\{v^2,(v-1/2)^2\}\right].
$$
This requires $0\le v\le1/2$. The resulting upper bound on $r/p$ increases up to $v=1/4$ and decreases thereafter, by differentiation. Its maximum is $9/32$, hence $r\le9/41$.

## A scalar solution above the intervening interval

For $0<h<1$ sweep $v$ from $1/4$ to $1/2$. For each $v$ set
$$
 t=\min\{1/2,ev/[3(1-h)]\},\quad A=(5/2-t-2v)/3,\quad
 d=A(1-2e)-\frac{2(1-e)(1/4-v^2)}{3v}.
$$
Use $e=\min(h,1/2)$ if $d\ge0$ there. Otherwise take the unique zero in $(0,\min(h,1/2))$. Define
$$
 g=\min\{h,1-2ev/3\},\qquad r(v)=\frac{v}{v+A(1-e)},
 \qquad I_E=\frac e{1-e},\qquad
 I_M=\frac{e^2}{9(1-g)}+\frac{g-2e/3}{4v^2}+\frac{2e}3.
$$
Write $r_B=r(1/4)$ and $v_*$ for the first $v$ with $I_M=I_E$. For $m\ge r_B$, take $r(v)=\min\{m,r(v_*)\}$. The answer is
$$
 K=\frac{g+2e(5v-1)/3}{r(v)}. \tag{2}
$$

For existence, $d(0)>0$. At fixed $v$ the derivative in $e$ is at most $-2/3+1/2<0$. At fixed $e$, $3\partial_v d$ is bounded below by
$(1-e)(2+1/(2v^2))-(1-2e)(2+1/(2v))>0$ on either piece. Thus $e(v)$ is continuous and nondecreasing, and $r(v)$ increases strictly. At $v=1/4$ we have $g\ge e$, giving $I_M\ge2e\ge I_E$. At $v=1/2$, $e=\min(h,1/2)$ gives $I_M\le I_E$ by substitution. At $v=1/4$, $A\le2/3$ and $d\ge0$ implies $A(1-e)\ge1/2$, proving the bounds on $r_B$.

The information crossing is unique. While $g=h$, $I_M-I_E$ decreases with $v$ at fixed $e$. Its partial derivative in $e$ is at most $1/(3v)-1/(6v^2)-1/3<0$ because $t\le1/2$. Once $g=1-2ev/3$ we have $I_M=(1-2e/3)/(4v^2)+2e/3\ge1\ge I_E$, with equality only at $e=v=1/2$.

In (1), $h$ may be replaced by $g$ since a difference requires $t=1/2$. The slope in $q$ is $Ad/p$, hence zero or nonnegative with $e=h$. Evaluate at $q=e$ and use $v=r A(1-e)/p$ and $t=ev/[3(1-g)]$ to obtain (2).

For sharpness, let $b=g-2e(1+v)/3$. Apply random answer names, independent role permutations within each side and fair orientation to the following masses. The derivative column is the flow **into** the named orientation and **out of** its reverse, before name and role permutations.

| Row | Total mass | Derivative |
|---|---:|---:|
| $112/112$ | $e/2$ | 0 |
| $112/122$ | $e/2$ | 0 |
| $111/222$ | $2ev/3-e/6$ | 0 |
| $000/111$ | $b$ | $b/(4v)$ |
| $000/000$ | $1-g-e/6$ | 0 |
| $112/111$ | 0 | $e$ |

All masses are nonnegative since $g\ge e$, $v\in[1/4,1/2]$ and $1-g\ge2ev/3$. The first two rows together contribute $e/6$ to mixed releases and $e/6$ to wrong agreeing pairs meeting a different wrong singleton. This choice keeps the constant-agreement mass feasible even at high handoff. The [handoff signal table](frontier_referee.md#lower-bound-without-assuming-symmetry-of-the-design) therefore holds with $g$ in place of $h$. Endpoint and mixed information are exactly $I_E,I_M$. The observed score $Z$ is $2v/r$ times the likelihood score on every positive-mass signal. Empty signals have zero derivative. The contrast derivative is $2e+b/(2v)$.

The information averaged with fractions $p,r$ is maximal among allowed designs because $I_M\ge I_E$ and either $r=m$ or $I_M=I_E$. The information lower bound is $(2v/r)(2e+b/(2v))$, giving (2). The interior approximation below handles zero latent masses and binding handoff caps.

For the displayed low-$h$ closed form, $6v d$ at $e=h,v=1/4$ equals $(6-37h+32h^2)/[24(1-h)]$. Thus $e=h$ throughout that sweep. Substitution gives $v=15r(1-h)/(2[9-(3+5h)r])$. The equality of informations becomes $v^2=3(1-h)/(4(3+5h))$, yielding the stated $r_*$ and formula.

## Exact convex program for all caps

This argument also justifies using a symmetric one-arrival score to prove necessity. It does not assume that competitors are symmetric, additive, nonadaptive or restricted to triples.

Group latent rows $z$ by answer renaming, role permutations within each side and exchanging the two sides. Pick one orientation per group and let $D_z$ be its contrast. Group observed signals $o$ by type $j\in\{E,M\}$, equality pattern, invalid flags and visible truth, recording the sign $s$ separately. A release is one signal within each type. Conditional on type $j$, on row $z$ draw a triple uniformly and set
$$
 B_{zo}=P(o\mid z,j),\qquad A_{zo}=E[s\,1_o\mid z,j].
$$
Each block of $B$ sums to one. Let $H_{zj}$ be its handoff sum. For $p_E=1-r$, $p_M=r$, solve
$$
 \begin{aligned}
 \min\quad & \alpha+h(\lambda_E+\lambda_M)\\
 \text{subject to}\quad &0<r<1,\quad r\le m,\quad\lambda_E,\lambda_M\ge0,\quad Au=D,\\
 &\sum_{o} B_{zo}u_o^2/p_{j(o)}\ \le\
 \alpha+H_{zE}\lambda_E+H_{zM}\lambda_M \quad\text{for all }z .
 \end{aligned} \tag{3}
$$
The score $s u_o/p_{j(o)}$ is rowwise unbiased. Averaging the inequalities proves the second moment upper bound and hence variance at most $(K-\Delta^2)/n$ for the sample mean.

The objective is linear and each squared term divided by its positive probability is convex. A pair score, $0<r<m$ and large positive prices and intercept give strict feasibility of the inequalities. The minimum exists for $h,m>0$. Mixing each row with universal agreement in proportion $h$ bounds all signal costs on any bounded objective sublevel. As $r\to0$, the row $000/111$ would lose its entire contrast. As $r\to1$, consider the alternating sum over the eight binary old triples with new fixed at $000$, weighting by $(-1)^{\#1}$. All mixed terms cancel because each sees at most two old roles, while the contrast sum is nonzero. Hence neither boundary can occur. These arguments also bound the score coordinates. The all-agree row makes $\alpha\ge0$, bounding both prices.

Let $\pi_z$ be multipliers on the row inequalities and $2w_z$ on $D-Au$. Stationarity and complementary slackness give
$$
 \sum_z\pi_z=1,\quad \pi\ge0,\quad H^\top\pi\le h\mathbf1,\quad
 (A^\top w)_o=(B^\top\pi)_o u_o/p_{j(o)}.
$$
Realize $\pi$ by fair orientation, uniform role permutations and uniform answer permutations on a finite alphabet. This makes each named triple meet its cap. Within each row shift mass into the named orientation at rate $w_z/2$ and out of the reverse at the same rate. The contrast derivative is $w^\top D$. For any old-majority triple, signal masses and derivatives are $B^\top\pi$ and $A^\top w$. The new majority reverses the derivative. Random permutations make all fully named observations within one signal equiprobable with equal derivatives. Hence the likelihood score is exactly the proposed score. A zero-probability observation has zero derivative.

Write $I_j=\sum_{o:j(o)=j}(B^\top\pi)_o(u_o/p_j)^2$. Stationarity in $r$ gives $I_M\ge I_E$, with equality if $r<m$. Complementary slackness gives
$$
 w^\top D=p_E I_E+p_M I_M=K .
$$
Each smaller panel is obtained by coarsening a containing triple of the same type. Handoff persists when another role is added. Conditional scores have mean zero, so information adds even with past-dependent assignments. Thus total information is at most $nK$.

To make this a genuine two-sided path, mix an arbitrarily small fraction $\epsilon$ of a symmetric full-support law with strict cap slack into the center. Such a law puts most mass on universal agreement. Keep the derivative fixed. Every type's information at the new center is at most its previous value divided by $1-\epsilon$. Cauchy–Schwarz then gives the lower bound $(1-\epsilon)K/n$ for universal unbiasedness. Let $\epsilon$ decrease to zero. The same proof works with the rescaled derivative in (2). For arbitrary estimators apply the [prior information inequality](frontier_referee.md#the-zero-mass-issue-is-real) on a short feasible interval about the smoothed center. For fixed $\epsilon$ information is continuous for finitely many panels. Take $n$ to infinity first, then shrink the interval, then send $\epsilon$ to zero. This establishes the first-order minimax mean squared error claim.

## Dimension and independent numerical checks

For unrestricted alphabet size each invalid role can be treated as a distinct private wrong answer. This preserves all triple releases, handoffs and $D$, and needs no hidden label. At most six wrong names are needed. With six available wrong names and valid rows there are 64 latent groups and 16 signals. With just two wrong names there are 31 groups and 14 signals. In each case the null space of $A$ has dimension six. The script verifies a rank lower bound modulo 1009 and exhibits six independent null vectors by varying the two centers and the four split values of $F,G$. This also supplies exact affine coordinates for the optimization. With a fixed smaller alphabet and invalids one can use the full matrix (3) directly.

The script checks the first switch on all 183 latent groups including invalids in rational arithmetic. It separately reconstructs the population, derivatives and pointwise bounds at 1,751 points on the scalar branch in floating point.

SciPy proposes parameters and populations. Rational arithmetic checks the upper bound on all 183 groups with invalids and the lower bound on only three valid names. In detail, take a strictly positive feasible population $\pi$ and a trial share $r_0$. Minimize the weighted second moment at this population and share exactly over the affine score family. Set $q_o=(B^\top\pi)_o u_o/p_{j(o)}(r_0)$. The vector $q$ annihilates every allowed score change, so $q^\top u$ is constant. With $J_j=\sum_{o:j(o)=j}q_o^2/(B^\top\pi)_o$, Cauchy–Schwarz gives the certified lower bound
$$
 \frac{(q^\top u)^2}{\max\{J_E,(1-m)J_E+mJ_M\}}.
$$
For the full family (3) makes this a bound against all competitors. For the common-constant comparison it applies only to that restricted family. No numerical optimizer success flag is used as a proof.

| $h$ | $m$ | $K$ rounded | Method |
|---:|---:|---:|---|
| .05 | .10 | .500000 | $h/m$ |
| .05 | .23 | .218672 | Program |
| .05 | .25 | .211711 | Program |
| .05 | .28 | .206310 | Program |
| .05 | .30 | .203531 | Closed form |
| .05 | .40 | .195887 | Closed form |
| .05 | .80 | .194323 | Handoff limit |

At $(.05,.25)$ the full optimum lies between $0.21171092$ and $0.21171094$. Requiring just one split constant for each of $F$ and $G$ even with independently optimized centers gives a value between $0.21238446$ and $0.21238449$. The gap is small and genuine. A near-optimal unrestricted score uses centers $(.03432847,.00381427)$, $F=(.49491401,.53051266)$ and $G=(.51017198,.50377385)$, listing splits containing the truth first. Distinct wrong votes and invalidity require no additional labels.

Run `python -B studies/escalation_audit/reviews/joint_referee.py` from the root under Python 3.12 with NumPy and SciPy 1.16 or newer.
