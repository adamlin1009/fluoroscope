# Independent check of the mixed-panel limit

**Verdict, 28 December 2026 UTC.** The proposed coefficient is sharp. The lower bound can be attained on a single population with a genuine two-sided path. The same result gives an exact rule for a fixed maximum count of mixed panels. [Executable checks](exposure_referee.py) use constructed votes only.

## Statement and upper bound

Use the [EA1 observation rule](../frontier.md) with unrestricted independent, identically distributed rows, at least three valid answers and possible invalid votes. Set $D=W_N-W_O$ and $\Delta=E D$ for the difference in wrong automatic releases. Choose one to three distinct roles before seeing this arrival's votes. A panel exposes the arrival to a mixture if it contains both old and new roles, even if it releases. Observe the selected votes and the truth exactly upon invalidity or disagreement. For every population require the expected total mixed count to be at most $n\alpha$, $0<\alpha\le1$. This places no separate limit on escalation. The lower bound allows choices based on earlier logs.

Put $r=\min(\alpha,3/4)$ and $p=1-r$. For $r\le1/3$ take $v=1/4$, $x=0$. Otherwise use
$$
v=1-\frac32\sqrt{\frac{p}{3-r}},\qquad
B=2v-v^2-1/4,\qquad x=\frac{v-1/4}{B}.
$$
The exact minimum worst-case variance over all universally unbiased estimators is $K/n$, where
$$
K=\frac1r+\frac{4x^2}{3-r}.
$$
It equals $1/\alpha$ through $1/3$ and $16/9$ from $3/4$ onward.

Draw an endpoint with probability $p$ and a mixed triple with probability $r$. Within each type draw uniformly. Use the [frontier pair scores](../frontier.md#attainment) with $c=1/2-v$, $t=1/2$, $A=(1+2c)/3$. The score is $2s(E-xA)/p$ on an endpoint and $2s(M-1/2)/r$ on a mixed panel. Here $E,M$ are the uncentered endpoint and mixed statistics, both zero on release, and $s=+1$ for an old majority, $-1$ otherwise. Keep the centers on releases. Pair cancellation gives conditional mean $D$. The [eight-arm reverse cycle](sparse_referee.md) also works if uniform draws are confined to its two endpoints and six mixed triples.

For $r\ge1/3$ set $B=2v-v^2-1/4$ also at the left endpoint. The identities
$$
\frac r{3-r}=\frac{2B}3,\quad A^2=\frac p{3-r},\quad
1-x=\frac{v(1-v)}B,\quad \frac{A(1-x)}p=\frac vr
$$
follow by substitution. Throughout, $1/4\le v\le1/2$ and $0\le x\le1/2$. In particular $1-2x=(1/4-v^2)/B$ on the middle branch.

Write $q$ for the mean escalation probability of the two endpoints. A failed endpoint has at least two failed pairs and $0\le E\le A$. A valid equal majority pair gives $|M-1/2|=1/2$. Otherwise $M-1/2$ is $v$ or $v-1/2$, each bounded in magnitude by $v$. Thus the second moment is at most
$$
4\left(\frac{A^2[x^2+(1-2x)q]}p+
\frac{1/4-(2q/3)(1/4-v^2)}r\right).
$$
This has intercept $K$. Its slope is zero for $r\ge1/3$ and $1/p-1/(2r)\le0$ otherwise. Independent draws give variance at most $(K-\Delta^2)/n$ for the sample mean.

## A two-sided path without a boundary limit

Put $a=x(4v-1)/6$ and $b=1-x-2a$. Let truth be 0. Randomly permute the three answer names including truth, and independently permute positions within each side. The table gives unconditional masses for the displayed orientations. Vary each mass by $\theta$ times its derivative.

| Old | New | Mass | Derivative |
|---|---|---:|---:|
| 112 | 112 | $(x-a)/2$ | 0 |
| 112 | 122 | $(x-a)/2$ | 0 |
| 111 | 222 | $5a/6$ | 0 |
| 000 | 000 | $a/6$ | 0 |
| 000 | 111 | $b/2$ | $b/(2r)$ |
| 111 | 000 | $b/2$ | $-b/(2r)$ |
| 111 | 112 | $a$ | $-2xv/r$ |
| 112 | 111 | $a$ | $2xv/r$ |

Here $0\le a\le x/6$ and $b\ge1/3$. All masses stay nonnegative for $|\theta|<r(4v-1)/(12v)$ when $x>0$, and $|\theta|<r$ when $x=0$. The contrast starts at zero with derivative $(b+4xv)/r=K$. Compared with the proposed boundary population, the last two rows gain $a$ each. Removing $a/2$ from each split/split row, $a/6$ from 111/222 and $5a/6$ from 000/000 leaves every observed cell unchanged.

At zero, the likelihood score for each named signal is its derivative divided by its mass. Uniform permutations give these ratios even with role ordering and answer names retained. Omit empty cells. New-majority scores have the opposite sign.

| Old-majority observation | Probability | Score |
|---|---:|---:|
| Endpoint release | $1-x$ | $-2xA/p$ |
| Endpoint split, all wrong | $x$ | $2v/r$ |
| Mixed release | $2xv/3$ | $-1/r$ |
| Correct pair, wrong singleton | $b/2$ | $1/r$ |
| Wrong pair, correct singleton | $b/2$ | $-1/r$ |
| Equal wrong pair, different wrong singleton | $2xv/3$ | $-1/r$ |
| Split wrong pair, singleton matches one | $2x/3$ | $2v/r$ |

These are exactly the centered estimates. The endpoint and mixed information satisfy
$$
r^2 I_E=4v^2\frac{x}{1-x}\le 4v^2\le
1-\frac{2x}3(1-4v^2)=r^2 I_M,\qquad p I_E+r I_M=K.
$$
The outer inequality is strict below $3/4$. Each smaller panel can be read from a containing triple of the same exposure type because an escalation persists. Conditional expectation of the triple score cannot increase information. Assignment rules depend only on past observations and independent randomness, so their conditional scores add with zero cross moments. If $L$ is the mixed count, the total information is at most $nI_E+E[L]\,(I_M-I_E)\le nK$. For $\alpha>3/4$ the two information values coincide. Differentiating unbiasedness and applying Cauchy–Schwarz gives variance at least $K^2/(nK)=K/n$ at the center.

For arbitrary estimators the first-order worst-case mean squared error coefficient is also $K$. On a feasible $[-s,s]$ each panel's information is at most $1+o(1)$ times its central value as $s$ decreases. Zero central information stays zero on this linear path. The [prior information argument](frontier_referee.md#the-zero-mass-issue-is-real) with density proportional to $(s^2-\theta^2)^2$ gives a lower bound $K^2/[nK(1+o(1))+10/s^2]$. Take $n$ to infinity first. This does not establish exact finite directional power or optimal finite error when bias is allowed.

## Two consequences

**Hard count.** A fixed maximum of $m\ge1$ mixed assignments among $n$ arrivals has exact coefficient $K(m/n)$ for the unbiased problem. The expected-count lower bound applies. To attain it, choose $L$ between the two nearest integers bracketing $nr$ with mean $nr$, using $r=\min(m/n,3/4)$. Randomize the positions and draw independently within each type. This minimizes count variance among integer counts with this mean, so $\operatorname{Var}(L)\le nr(1-r)$. Conditional on $L$, the sum's variance is linear in the counts and its mean is affine in $L$. Total variance can only decrease relative to independent type draws. At $m=0$ identification fails. With $x=0$ the path changes the contrast while every pure panel still observes a uniform unanimous answer and no label.

**Necessary allocations for $\alpha>1/3$.** At the displayed center, any attaining policy must use only triples almost surely. For a pure pair, valid agreement merges endpoint releases and splits. For a mixed pair, agreement merges mixed releases and a split wrong majority with one matching vote. Both mergers lose information strictly when $x>0$. Singletons lose it too. Equality in Cauchy–Schwarz forces the estimator to equal the sum of the displayed likelihood scores divided by $n$ almost surely.

Let $\pi_j$ be the expected share for triple $j$ at the center. Perturb the population toward any supported row $z$ by mixing in a point mass of weight $u$. The estimator equality still holds on that support. Conditional on choosing $j$, the central score now has mean $uS_j(z)$. Divide unbiasedness by $u$ and let $u$ tend to zero. Continuity of finite-horizon assignment probabilities yields $\sum_j\pi_j S_j(z)=D(z)$.

Applying this to 000/111 and its swap forces total mixed mass $r$ and equal endpoint weights $p/2$. On 000/000 the two mixed orientations must balance. On 111/112 let $w$ be the total mixed mass using the repeated new pair as majority. The equation becomes
$$
-A-1/2+w/r-2v(r/2-w)/r=-1,
$$
so $w=r/6$. Permuting roles and swapping sides gives this weight for each of the six within-side pairs. At least eight triples must therefore have positive expected shares. This is a statement about frequencies at the hard population, without a claim about each realized schedule.

## Reproduction

Run `python -B studies/escalation_audit/reviews/exposure_referee.py` from the project root under Python 3.12. Both supports pass all 3,263 equality patterns, including invalids. The mass transfer preserves all 897 named observation cells across the 41 allowed panels. Exact rational calculations cover 2,003 caps, including 26 full likelihood checks. The count check covers every positive budget through 64 arrivals. These computations check the derivation independently of any replay outcomes.
