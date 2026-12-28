# A sharp limit with three votes per arrival

Independent efficiency review for EA1, 28 December 2026. This is a mathematical and synthetic check. I used the plan and the supplied task and research note, without opening evaluation data. The worst case below is deliberately adverse. It does not predict the sample size on a given bank.

**Main result.** For three or more possible answers, eight equally likely panels suffice for an exact worst-case solution. Each independent arrival contributes one observable sign. Its probability of being positive is $1/2+3\delta/8$, where $\delta$ is new minus old wrong releases per arrival. A three-answer family makes every available panel at most as informative as that one sign. This holds even for procedures that choose unequal allocations, decide which statistic to use after seeing the logs or use a biased estimate.

For the plan's two-sided 5% directional gate at both signs of $10/1{,}000$, **139,534 independent arrivals** are necessary and sufficient for a uniform 80% guarantee if randomized decisions at the critical count are allowed. An ordinary equal-tail exact test first passes at 139,670. The design uses three votes per arrival and routes three quarters of arrivals to mixed panels. These requirements can be prohibitive. If deliberate abstention is feasible, a simpler design with no mixed panels attains the same precision at the cost of mandatory review on at least three quarters of arrivals.

## What the comparison assumes

Write $X=(X_0,X_1,X_2)$ for old votes, $Z=(Z_0,Z_1,Z_2)$ for new, and $Y$ for the unique correct answer. A missing vote is invalid. A panel releases only when every vote agrees on one valid answer. Let $H$ denote escalation, $W$ the indicator of a wrong release, $D=W_N-W_O$ and $\delta=E D$. A positive contrast favors keeping old.

* Each arrival has one selected panel of up to three of the six roles. Only the selected votes and any allowed covariates are visible. The correct label is available on every escalation. A unanimous endpoint has no independent label. The setting excludes extra calls, secret adjudication and free full predictions on a larger pool.
* A common law of the six isolated potential votes suffices. The upper bound needs less. The same pair scores must have the same means wherever used, under the relevant assignment and population. Stability of each single role can fail to ensure this. Correlation between voters is unrestricted.
* For the exact upper experiment, draw arrivals independently from a common population and randomize each arm independently. The lower experiment allows arbitrary choices among the available panels, including adaptation to earlier observations. Covariates may be constant. Repeated questions with one shared source assignment require separate treatment.
* This is a limit in number of arrivals under a hard cap. Extra labels, safety, model time and review costs have separate consequences. This comparison gives no automatic certificate of absolute safety.

## Eight panels and one sign

Use indices modulo three and fix the order and matching before routing. Define two pair scores on a conceptual full row

$$
F(a,b)=1\{a=b\text{ is valid and wrong}\},\qquad
G(a,b)=1-1\{a=b=Y\}.
$$

Let $F^O_i=F(X_i,X_{i+1})$, $F^N_i=F(Z_i,Z_{i+1})$ and $G_i=G(X_i,Z_i)$. Implement the following table by **returning $T=0$ immediately on a release**. Evaluate the formula only with the visible escalation label.

| Arm | Votes | $T$ on escalation | Sign $S$ |
|---|---|---|---|
| $O$ | $X_0,X_1,X_2$ | $\sum_i F^O_i$ | $2T-1$ |
| $N$ | $Z_0,Z_1,Z_2$ | $\sum_i F^N_i$ | $1-2T$ |
| $M_i$ | $X_i,X_{i+1},Z_i$ | $G_i-F^O_i$ | $2T-1$ |
| $R_i$ | $Z_i,Z_{i+1},X_i$ | $G_i-F^N_i$ | $1-2T$ |

Each of the eight individual arms gets probability $1/8$. On an escalated endpoint, at most one pair agrees on a valid wrong answer. On a mixed panel, $F=1$ implies $G=1$, and on a release $G-F=0$. Thus every $T$ is binary even with invalids.

The full-row equalities $T_O=\sum F^O_i-3W_O$ and $T_N=\sum F^N_i-3W_N$ give

$$
T_O-T_N+\sum_i(T_{M_i}-T_{R_i})=3D,\qquad
\sum_{\text{eight arms}} S=6D.
$$

The common cross terms cancel once each. Each of the three same-origin pairs appears once at its endpoint and once in a mixed arm. Consequently $E[S\mid X,Z,Y]=3D/4$. Across independent arrivals, $K=\#\{S=+1\}$ has distribution $\mathrm{Binomial}(n,1/2+3\delta/8)$. The unbiased estimate and its population variance are

$$
\widehat\delta=\frac43(2K/n-1),\qquad
\operatorname{Var}(\widehat\delta)=\frac{16/9-\delta^2}{n}.
$$

The sign discards ancillary information on the adverse family below. On easier populations it can discard a great deal of useful information. For instance, if all roles are always correct, the sign still varies with the assignment. Estimating the four stratum means separately, using additional controls or reweighting the allocation can be far better on such populations. Doing so changes the exact binomial experiment.

**A no-mixing control.** Keep $O,N$. Replace the six mixed arms by each old pair and each new pair with a third role forced to abstain. Always review these six arms. Set $T=F$ there, with sign $1-2T$ for old pairs and $2T-1$ for new pairs. The same sum holds. If abstention requires no model call, the expected number of substantive calls is $2.25$ per arrival. Forced labels count in full, including those on agreeing pairs. This comparison is feasible only where the review policy permits these deliberate referrals.

## A family that makes every panel equally informative

Use three valid answers named 0, 1, 2, initially with truth 0. Draw a row of the following table with probability $w$. For parameter $|t|\le 1/3$, keep the displayed orientation with conditional probability $(1+ht)/2$, otherwise swap the two groups. Independently permute the three roles inside each group and apply one uniform permutation to the names of all votes **and** the truth.

| Old | New | $w$ | $h$ | $D$ in displayed orientation |
|---|---|---|---|---|
| 000 | 111 | $1/3$ | $1$ | $1$ |
| 111 | 112 | $1/9$ | $-3$ | $-1$ |
| 111 | 122 | $2/9$ | $-3$ | $-1$ |
| 112 | 112 | $1/3$ | $0$ | $0$ |

The contrast is $\delta=4t/3$. Every observable cell has probability $a+bt$ for constants $a,b$. For any fixed endpoint or mixed triple with old majority, the table below gives the cell groups. Names and within-group role order, conditional on a group, are uniform over the appropriate permutations at every $t$. The groups therefore describe the entire signal including the selected votes, visible truth and escalation status. The new-dominant arms exchange old and new and negate the slopes.

| Arm | Observable signal group | $a$ | $b/a$ |
|---|---|---|---|
| $O$ | Unanimous, truth hidden | $1/2$ | $-1$ |
| $O$ | Split vote, all wrong | $1/2$ | $+1$ |
| $M$ | Old pair correct, singleton wrong | $1/6$ | $+1$ |
| $M$ | Old pair wrong and equal, singleton correct | $1/6$ | $-1$ |
| $M$ | Unanimous, truth hidden | $1/6$ | $-1$ |
| $M$ | Old pair wrong and equal, singleton a different wrong answer | $1/6$ | $-1$ |
| $M$ | Old pair two different wrong answers, singleton matches one | $1/3$ | $+1$ |

For an example calculation, the last row requires drawing a split majority pair. In rows two and three of the latent table, only the swapped orientation can supply it and its probability there is $2/3$. Row four supplies it with probability $2/3$ in either orientation. The resulting mass is $(1/9+2/9)(1+3t)/3+(1/3)(2/3)=(1+t)/3$. A direct integer check of every signal appears in the companion code.

For each allowed triple, $b/a$ is its observable sign. Thus drawing a Bernoulli sign first, with positive probability $(1+t)/2$, and then drawing the rest of the log from its conditional law at $t=0$ exactly simulates the panel. Conversely the sign is readable from the triple. If $|b|\le a$ suffices for a coarser log, the simulator uses conditional cell probabilities $a+b$ for the positive sign and $a-b$ for the negative sign. These are nonnegative and sum to one on each sign.

This last argument covers more than the routine setting. With the truth revealed even on agreement, an old pair has slopes $+1,-1,+1$ on both correct, both same wrong, or two distinct wrong votes respectively. A cross pair has slopes $+1,-1,0$ on only old correct, only new correct, or both wrong, including each subtype of the last event. A single vote or no votes follows by discarding observations. Revealing the truth on a mixed triple also adds no information in this family because its unanimous answers are always wrong and the two remaining answer names are symmetric. A fully labeled endpoint **does** have a cell with $|b/a|=2$, so this lower bound does not cover auditing automatically released endpoint triples.

**Why other designs cannot evade this bound.** A disconnected design may lose identification. A nonuniform design, a connected graph, random allocation selected after a pilot, or a decision to fit controls after seeing the observations can all be simulated from at most $n$ independent signs on this family. Conditional on any earlier log, choose the next arm using the procedure's own rule and then simulate its signal from the next sign. Extra randomization is free. Stopping by a hard cap of $n$ also fits this argument. The same likelihood calculation covers a within-arrival decision tree if each terminal history is obtained by restricting or coarsening the allowed signal on its final set of roles. For a terminal path its selection factor depends only on that path and independent randomness, so $|b|\le a$ is preserved. A path that exposes a label and then reuses it on a fully observed unanimous endpoint is outside the model. An expected sample size limit alone is a different problem.

Any unbiased estimator on all populations must, after conditioning on the sign count in this simulator, have conditional mean $(4/3)(2K/n-1)$. To see uniqueness, subtract this estimator and write the zero expectation as a polynomial in $p/(1-p)$ after dividing by $(1-p)^n$, where $p=(1+t)/2$. It vanishes throughout an interval, so all its coefficients are zero. Conditional variance is nonnegative. This proves the exact minimax variance $16/(9n)$ among universally unbiased estimators, attained at zero in the adverse family. The directional test bound next does not require unbiasedness or asymptotic regularity.

## Exact decision gate

Under zero the sign count has parameter $1/2$. Under either specified shift the two experiments are reflections. Symmetrizing any decision by random reflection cannot reduce its worse correct-decision probability. It makes each null tail consume at most $\alpha/2$. For the positive shift, the likelihood ratio is increasing in $K$. Moving rejection probability from a lower to a higher count at fixed null mass increases power. This is the simple-hypothesis test argument of [Neyman and Pearson (1933)](https://doi.org/10.1098/rsta.1933.0009). Reflect the optimal upper rejection region for the other sign. The regions at the study's cutoffs are disjoint. Each wrong-direction probability is at most its null tail by monotonicity.

Take $c$ such that $P_0(K>c)\le0.025\le P_0(K\ge c)$. Declare old when $K>c$ and, at equality, with probability

$$
r=\frac{0.025-P_0(K>c)}{P_0(K=c)}.
$$

Declare new by the reflected rule on $n-K$, otherwise remain inconclusive. The nonrandom equal-tail version sets $r=0$. Inverting the ordinary exact binomial interval and transforming its endpoints by $(8p-4)/3$ gives the corresponding interval for $\delta$. Use the same boundary convention for a declaration and its reported interval.

| Absolute change per 1,000 | Minimum $n$ with boundary randomization |
|---|---:|
| 5 | 558,141 |
| 10 | 139,534 |
| 20 | 34,883 |

At 10, $n=139{,}534$ gives $c=70{,}133$, $r\simeq0.43440735$ and power $0.8000006922$. One fewer arrival gives $0.7999999791$. Optimal power is nondecreasing because the procedure may ignore an extra observation. With both boundary tails omitted, the first passing equal-tail test is $n=139{,}670$, $c=70{,}201$. That last search scans each integer from the randomized lower bound since the nonrandom power can oscillate. Other allocations of the type-I error or ancillary randomization are distinct procedures.

For $n=140{,}000$, take $K>70{,}367$ to keep old decisively or $K<69{,}633$ to select new. The strict rule yields the following probabilities. Both signs have identical rows. Under zero either declaration counts as an error.

| Absolute change per 1,000 | Correct and decisive | Wrong | Inconclusive |
|---|---:|---:|---:|
| 0 | 0 | 0.0494868 | 0.9505132 |
| 5 | 0.2873135 | 0.0003793 | 0.7123072 |
| 10 | 0.8000776 | $9.18\cdot10^{-7}$ | 0.1999215 |
| 20 | 0.9998681 | $1.77\cdot10^{-14}$ | 0.0001319 |

**Cost and relevance.** At the null of the adverse family, endpoint review probability is $1/2$, mixed review probability is $5/6$, and the mean review rate is $3/4$ for the mixed design or $7/8$ for forced abstention. At 140,000 arrivals this is 420,000 calls and 105,000 expected reviews for the mixed design, or 315,000 substantive calls and 122,500 expected reviews with free abstention. These are adverse-family expectations. A hard budget must allow up to one review per arrival. The family has unusually frequent errors and referrals. A smaller worst-case subclass arises by using this law on a known proportion $\lambda$ of arrivals and making all other arrivals unanimously correct. Even revealing stratum membership gives local variance coefficient at least $16\lambda/9$ at zero, since the hard-stratum contrast is $\delta/\lambda$ and its per-arrival information conditional on membership is $9/(16\lambda^2)$ at zero. Both expected handoff rates for the ordinary mixed design scale by $\lambda$. Uniform guarantees over the unrestricted class should not be described as typical power requirements.

## What can be optimized on a less adverse population

Here $g_a$ are signed, observable arm contributions whose expectations sum to $\delta$. For a finite unrestricted full-row law this amounts to $\sum_a g_a(s_a(x))=D(x)$ for every row $x$, with $s_a$ the authorized signal. Necessity follows by choosing point masses. Arbitrary stable roles and any finite answer alphabet can be handled by a matrix with one row per full state and one column per arm-signal cell. A cell column is its indicator on those states. The feasible set is a particular solution of the matrix equation plus its null space. Equivalently, expand a correction in a product basis of vote coordinates and the truth coordinate. Terms supported on only one panel must vanish. For shared subsets their coefficients across the panels containing the subset must sum to zero. Also impose no dependence on truth at every release. This accounts for higher-order overlap controls.

For fixed fractions $p_a>0$ and independent arrivals, estimate by summing separate sample means. The variance coefficient is
$$
V=\sum_a\frac{\operatorname{Var}(g_a)}{p_a}.
$$
At an interior finite full law this optimization covers the regular, asymptotically linear efficiency bound. In detail, perturb any full-state probabilities by $1+\epsilon h$ for mean-zero $h$. The observed log score is $E[h\mid s_a]$. Any influence function $\phi_a$ must have covariance with this score equal to $E[(D-\delta)h]$ for every $h$. Therefore $\sum p_a\phi_a(s_a)=D-\delta$ pointwise. Centering within arms decreases variance and preserves this equation. Conversely take $\phi_a=(g_a-Eg_a)/p_a$. This supplies each such centered influence function, with squared norm $V$. A boundary law or a different model for the conditional votes can change the tangent space.

For a chosen null-space basis, write $g_a=g_a^0+B_a^\top b$. The optimum solves
$$
\left(\sum_a\frac{\operatorname{Cov}(B_a)}{p_a}\right)b
=-\sum_a\frac{\operatorname{Cov}(B_a,g_a^0)}{p_a}.
$$
A pseudoinverse handles redundant controls. Fit on visible development feedback, regularize weakly observed cells and freeze before testing. Only **within-arm** covariances are required. For a fixed total expected budget with cost $c_a>0$ per draw, eliminating the sample sizes gives the convex objective $\sum_a\sqrt{c_a}\operatorname{SD}(g_a)$ and fractions proportional to $\operatorname{SD}(g_a)/\sqrt{c_a}$. This follows by Cauchy–Schwarz. Floors, hard label caps and safety constraints require their own constrained optimization. An observed zero variance on a small development sample does not authorize dropping an identifying arm.

### The supplied single bridge

Let $a,d$ be the two representatives. Use signed baseline terms $U=H_O L_a$, $V_N=-H_N L_d$, $B=H_B(L_d-L_a)$, with invalid role loss zero. Let $a^*=a$ on valid responses and $a^*=(a,Y)$ on invalids, and similarly for $d^*$. The entire universal family is

$$
(U+f(a^*),\quad V_N+h(d^*),\quad B-f(a^*)-h(d^*)).
$$

Indeed, varying either private teammate while holding everything else fixed forces the old correction to depend only on $(a,Y)$. A valid $a$ can occur on a release, forcing independence of $Y$ there. An invalid vote always triggers a visible label. Repeat for new, and the bridge correction is determined. Common allowed covariates may be arguments throughout. Center all variables and use $w_a=1/p_a$. The old control satisfies

$$
(w_O+w_B)f+w_B E[h\mid a^*]=w_B E[B\mid a^*]-w_O E[U\mid a^*].
$$

The new equation exchanges the two sides, using $V_N$ in place of $U$. These are finite least-squares equations.

The sharp worst-case regular coefficient of this three-arm design is 4, or 4.5 under equal allocation. The three variances are at most $(1/4,1/4,1)$. For simultaneous saturation take fair binary truth, two opposite representatives with independent fair orientation, and both endpoints always escalating. Each representative alone carries no information about any of the terms, so zero controls are optimal. The minimizing fractions are $(1/4,1/4,1/2)$. For interior regularity mix in an arbitrarily small fully supported law. Variance of a mixture dominates the weight on the original component times its variance.

A second example has probability $s$ of opposite representatives and otherwise common, unanimously released votes. On the opposite stratum let only the wrong representative's panel escalate. Randomize truth and role orientation fairly. The contrast vanishes pointwise yet the three handoff rates are $s/2,s/2,s$. Controls still cannot help. The optimum coefficient is $s(1+\sqrt{2-s})^2$, tight under those handoff caps since the means of each binary catch term are at most $s/2$ and $E[B^2]\le s$. This example explains how a paired comparison can be much easier.

With several two-role old–new links, scalar path weights also leave controls unused. One exact class uses a table $Q_{ij}(x,y)$ per link with $\sum_{ij} Q_{ij}(x,y)=1\{x\ne y\}$ for valid $x$, and zero on invalids. Use $H_O\sum Q_{ij}(X_i,Y)$, $-H_N\sum Q_{ij}(Z_j,Y)$ and $H_{ij}[Q_{ij}(Z_j,Y)-Q_{ij}(X_i,Y)]$ with the foregoing single-role controls per link. The sum identity holds even if the tables vary by both answer and truth. Their joint fitting must keep the shared endpoint covariances.

### All triples, with symmetry only within each group of roles

Draw from four strata $O,N,M,R$. Inside $M$ choose one of the nine old-pair/new-singleton triples uniformly, and similarly for $R$. Require the contribution rule to be unchanged by within-group role permutations. There is no assumption here that the role responses are exchangeable. For any two valid-equal votes $x,x$, first take every pair potential to equal $L(x,Y)=1\{x\ne Y\}$. On all other vote pairs use arbitrary functions of both votes and $Y$. Use separate symmetric tables $F_O,F_N$, and an oriented cross table $G(\mathrm{old},\mathrm{new},Y)$. Suppress $Y$ in the notation. Write $\overline F$ for the average over the three endpoint pairs. The signed terms are

$$
\begin{aligned}
g_O&=H_O\overline F_O, &
g_N&=-H_N\overline F_N,\\
g_M(x,x',z)&=H_M\left[\frac{G(x,z)+G(x',z)}2-F_O(x,x')\right],\\
g_R(z,z',x)&=H_R\left[F_N(z,z')-\frac{G(x,z)+G(x,z')}2\right].
\end{aligned}
$$

For the full space, allow any table $P$ to have diagonal $L(x,Y)+u_P(x)$ for valid $x$. Replace the zero release contributions by $u_O,-u_N,u_G-u_O,u_N-u_G$, respectively, evaluated at the released vote. These are observable. If answer names are exchangeable and rules invariant to relabeling, the $u$'s are constants that can be removed by arm centering.

**Completeness.** For any universal symmetric representation set $h_O=g_O+W_O$, $h_N=-g_N+W_N$. The identity requires $h_O-h_N+E_{\rm subset}(g_M+g_R)=0$ for every full row. Fix the truth and set the groups to constant votes $xxx,zzz$. Then
$$
G(x,z)=h_O(xxx)+g_M(x,x,z)=h_N(zzz)-g_R(z,z,x).
$$
Hold only the new votes constant at $zzz$ and let old vary. The identity becomes
$$
h_O(X)=\operatorname{avg}_{i<j}
\left[\frac{G(X_i,z)+G(X_j,z)}2-g_M(X_i,X_j,z)\right].
$$
Averaging a symmetric pair table over triples is injective. Testing $xxx$ recovers its diagonal and $xxy$ recovers each off-diagonal. Thus the bracket cannot depend on $z$ and defines $F_O$. Exchange groups to obtain $F_N$. Observability on valid-equal triples gives exactly the three diagonal restrictions. This proves that every symmetric observable representation has the displayed form.

When treating answer names symmetrically, use separate same-origin parameters for one correct versus neither correct on valid unequal votes. For $G$, distinguish old correct, new correct and neither correct. This yields seven free values with three or more valid answer classes, or four in valid binary tasks. Add invalid plus correct, invalid plus wrong, and double-invalid cells where relevant, preserving orientation for $G$. Finer distinctions are sensible only with enough development examples.

**Strict improvement is possible.** As a constructed binary example let $(r,s)$ count wrong old and new voters. Give masses 0.495 each to $(0,2),(1,2)$ and distribute the remaining 0.01 uniformly over all 16 count cells, with roles and truth names randomized. At fractions $(1/8,1/8,3/8,3/8)$ the minimized variance coefficient is 0.45956 with one common same-origin disagreement value and one common cross value. Separate same-origin values give 0.28018. Orienting the cross disagreement gives 0.27277. This example was selected to demonstrate a strict gain, without any estimate of typical performance.

### Binary tasks have a different regular limit

For binary questions, the three-answer adverse family is unavailable. With or without invalids, for fixed nonadaptive assignment and the regular full-law variance criterion, the [rational certificate](efficiency_check.py) gives
$$
1.644349678615 < \inf_{\text{design}}\sup_{\text{law}}\inf_{\text{representation}} V
< 1.644349678616 .
$$
This is a local variance result. The exact three-answer sample-size lower bound does not follow for binary tasks. The eight-arm upper guarantee still works for binary questions, including invalids.

A pair or singleton can be simulated by dropping votes from a containing triple. Whenever the subset escalates, so does the containing triple. For a symmetric adversarial law, average the design and the signed contributions over within-group role permutations, answer-name swap and group swap with sign reversal. The identity is preserved. The variance cannot increase because $(g,p)\mapsto\operatorname{Var}(g)/p$ is a convex quadratic perspective, with zero contribution allowed on an unused arm. More explicitly, an arm receiving pooled probability $\sum_j p_j$ and pooled signed contribution $\sum_j g_j$ has variance ratio at most $\sum_j\operatorname{Var}(g_j)/p_j$. Apply this to the symmetrized mixture of permuted designs with each contribution and probability scaled by its mixture weight. This handles unequal probabilities and includes designs omitting some triples. At a symmetric full-support law, one may therefore take fractions $(p/2,p/2,(1-p)/2,(1-p)/2)$, uniform mixed subsets, a common same-origin disagreement value $c$ and a common cross disagreement value $k$.

For a lower certificate mix the count cells $(0,3),(1,3),(2,2),(2,3)$ with weights

$$
(0.360884596762475,\ 0.170010832329133,\ 0.344034833748961,\ 0.125069737159431).
$$

Randomize group swap, roles and the two answer names uniformly. Approach this law from symmetric full support using the variance-mixture argument above. Let $A,B$ be the covariance matrices of the endpoint and mixed features multiplying $v=(1,c,k)$. The optimized coefficient over the fractions is
$$
4\big(\sqrt{v^\top A v}+\sqrt{v^\top B v}\big)^2.
$$
At the rational $p_*=0.255960648577495$ solve the two linear normal equations minimizing $x^\top J x$ with $x_0=1$, where $J=A/p_*+B/(1-p_*)$. Then $x^\top Jv=x^\top Jx$ for any $v$ with $v_0=1$. Applying Cauchy–Schwarz separately in the two covariance forms gives the rational lower certificate
$$
4\,\frac{(x^\top Jx)^2}
{\max\{x^\top Ax/p_*^2,\ x^\top Bx/(1-p_*)^2\}}.
$$

For the upper certificate take $p_*$ and this same $x$, which gives $c\simeq0.0013570552$, $k\simeq0.8542212371$. Bound each variance by its second moment about a fixed approximate mean. The unsigned centers are $0.135967963822096$ for endpoint terms and $0.400323690648559$ for mixed terms, reversing signs for the negative terms. Average over mixed subsets. The maximum of the combined weighted second moments over all 16 count cells bounds the criterion at every law, including asymmetric ones. Both calculations use rational arithmetic in `check_binary()`. Floating point is used only for displaying this certificate and for the separate illustrative asymmetry example.

**Allowing invalids.** The valid-only lower law remains available as a full-support limit. For an upper certificate keep the same valid-vote tables. On any pair involving an invalid, use $1/5$ for either potential, except when the other vote is valid and wrong. In that case use $-1/50$ for a same-origin pair and $5/6$ for a cross pair. A negative potential is permissible because the arm contributions are signed estimating terms. In the 84 additional count cells containing invalids, the combined weighted second moment around the same fixed centers is at most $1.643414843$. This leaves the valid-only bound unchanged to the displayed precision. The lower certificate assumes a class with arbitrary valid binary laws, without any required positive minimum invalid rate.

## Failure modes and variance accounting

**A drift invisible in the individual marginals.** Fix truth 0 and independent fair binary votes at both endpoints and in $R$. In $M$ copy one fair old vote to its old teammate, keeping the matched new vote independent. Every single role still has its correct marginal law. The mean of the old $F$ jumps from $1/4$ to $1/2$ and the cross mean stays fixed. The eight-arm contrast has bias $-1/4$ at true zero. More generally the bias is the average over $i$ of
$$
(E_O-E_{M_i})F^O_i+(E_{R_i}-E_N)F^N_i+(E_{M_i}-E_{R_i})G_i .
$$
These include latent quantities. Routine logs need not settle their stability. A reproducible isolation protocol and a separate audited validation are stronger safeguards than a check of single-vote frequencies.

**Partial or corrupted labels.** A missing escalation label with known positive, conditionally independent observation probability $q$ permits weighting the escalation bit by $1/q$ when observed. That restores its mean and destroys the Bernoulli gate. If errors can occur adversarially on an unconditional fraction $\eta$ of assigned arrivals, each sign flip can change the scaled score by at most $8/3$. Thus the worst bias from label corruption alone is bounded by $8\eta/3$. At $\eta=0.00375$ that budget already equals 10 per 1,000. A common wrong reference propagated consistently to every arm changes the estimand to errors relative to that reference. Differential mislabeling can break the cancellation itself.

**Fixed rows and complete randomization.** For $m$ fixed sources, fixed positive arm sizes $n_a$, potential signed contributions $g_{ia}$ and row total $D_i=\sum_a g_{ia}$, simple complete randomization gives
$$
\operatorname{Var}_{\rm assign}\!\left(\sum_a\overline g_a\right)
=\sum_a S_a^2/n_a-S_D^2/m ,
$$
where finite-population variances use denominator $m-1$. This follows by expanding the finite-sampling covariances, including $-S_{ab}/m$ for two distinct arm means. The row total must actually be fixed before assignment. When subset draws are also randomized, use the individual triples as arms or add the conditional subset-draw variance. Estimating only the first sum is conservative in expectation for the fixed bank. On independent fresh sources the superpopulation variance of the bank mean restores the missing term. Reassignments of the same bank do not multiply the source count. Multiple graph paths reuse arms, so for vector contributions the covariance is the corresponding sum of within-arm covariance matrices divided by their arm sizes, with the analogous finite-bank subtraction. Combine paths with that covariance matrix, including off-diagonals.

For the sign design with independent arm draws on fixed full rows, the signs are independent with generally unequal probabilities $1/2+3D_i/8$. The count is Poisson-binomial. [Hoeffding's Theorem 4](https://repository.lib.ncsu.edu/bitstream/1840.4/2268/1/ISMS_1955_128.pdf) bounds the lower CDF by the common-probability binomial CDF from above at integer cutoffs no greater than the mean minus one, and from below at cutoffs at least the mean. At the stated strict test's null and ±10 targets these directions give conservative null rejection and a lower power guarantee for independent draws conditional on the bank. The exact iid decision optimality statement is for the population model. Fixing arm counts changes the dependence and the binomial calculation no longer follows.

**Shared source groups.** With independent identically distributed clusters, one assignment per cluster and a per-arrival estimand, let $m_j$ count arrivals and $Y_{ja}$ sum signed contributions in cluster $j$ under arm $a$. Write $\mu=E m_j$, $b_a=E Y_{ja}$, and use the sum of arm-specific mean cluster totals divided by the overall mean cluster size. For fixed fractions or their independent randomized analog the first-order contribution per cluster is
$$
\psi_j=\frac{1}{\mu}\left[\frac{Y_{jA_j}-b_{A_j}}{p_{A_j}}-\delta(m_j-\mu)\right].
$$
Estimate variance by the empirical variance of the fitted cluster contributions divided by the number of independent clusters. Include randomization strata in the centering if applicable. This ratio is generally only asymptotically unbiased. It needs independent clusters, finite second moments, stable positive fractions, enough clusters in every stratum and no dominating cluster. For a fixed bank use the known total arrival count to scale the finite-population variance formula for cluster totals. Avoid treating siblings as independent trials. Duplicating each arrival $k$ times under one assignment leaves the estimate unchanged and makes an item-level variance estimate about $k$ times too small. One uniform member per independent cluster recovers a sign experiment for the **cluster-weighted** target. Recovering a per-arrival target that way requires appropriate probability-proportional-to-size sampling or explicit weights.

## Offline reproduction

Run from the repository root. The script uses only NumPy, SciPy and the standard library, reads no data and prints JSON.

```sh
artifacts/reviewer/expansion/venv/bin/python studies/escalation_audit/reviews/efficiency_check.py
```

The checker enumerates 62,500 four-answer rows including invalids for both upper designs, compares exact integer coefficients on 636 supported routine triple signals across all 20 triples, and tests 40 richer, fully labeled subsets and the two excluded endpoint audits. It verifies the binary sandwich, the constructed asymmetric example and the directional gate. `gate(n, delta=0.01, alpha=0.05)` returns the integer cutoff and both randomized and strict decisions' probabilities. `minimum_n(delta=0.01, alpha=0.05, power=0.8)` gives the smallest randomized size. These gate computations use SciPy binomial tails. The closest pass and fail probabilities warrant independent high-precision confirmation.
