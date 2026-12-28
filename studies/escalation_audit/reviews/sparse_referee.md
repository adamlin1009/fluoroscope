# What a low rate of routine reviews buys

Independent mathematical review of EA1. I used [the plan](../plan.md), [service scores](../feedback.py) and [the three-vote analysis](efficiency.md). All checks below use constructed rows only.

The original sparse score is valid. A change to the mixed panels improves the uniform variance bound from $64h/9$ to $4h$ at actual handoff rate $h$. **Neither score wins on every population.** With a separate cap on the handoff probability of each triple and at least three valid answer classes, a centered estimator attains an exact minimax variance slightly below $4h/n$ for small $h$.

Use the notation of [the efficiency review](efficiency.md). In particular $D=W_N-W_O$, $\Delta=ED$, and an invalid vote forces review. A stable joint potential row suffices. At each independent arrival select up to three distinct roles before seeing their votes. Only the selected votes and the correct answer on a routine escalation are observed. No supplemental labels. The number $n$ counts independent arrivals. We count model calls and reviews separately.

## Original sparse eight

Write $f(a,b)=1$ if $a=b$ is valid and wrong, zero otherwise. Use the original cyclic $O,N,M_i,R_i$ with $R_i=(Z_i,Z_{i+1},X_i)$ and uniform independent assignment. Before multiplying by the orientation sign, the endpoint score on escalation is the sum of its three $f$ values. The corresponding mixed score is $f(a,z)-f(a,b)$ for votes $(a,b,z)$ in their assigned order. Multiply by $+1$ for old-majority panels and $-1$ for new-majority panels. Return zero on release. At most one pair on an escalated endpoint is valid and equal. The two mixed terms cancel on each release. The shared cross terms cancel between mixed arms, and the three pair terms at each endpoint cancel except for $-3W_O+3W_N$. Thus the score $S$ lies in $\{-1,0,1\}$ with $ES=3\Delta/8$.

There is a **sharp joint envelope** for this score. Write $d=|\Delta|$, $h=P(H)$ and $q=P(S\ne0)$ under this assignment. For three or more valid labels the entire feasible region at $0\le d\le1$ is

$$
d/2\le h\le 1-d/8,\qquad
3d/8\le q\le\min(h,3/4)-d/8 .
$$

To see this, count handoffs $R$ and nonzeros $U$ over eight arms of one row. Let $A,B,C$ be the index sets of wrong valid agreements on old cyclic pairs, new cyclic pairs and matched cross pairs. For $D=0$ with both endpoints releasing wrong, $U\le6$ directly. Otherwise at $D=0$, $|A|,|B|\le1$ and

$$
U=2\big(|C|+|A\setminus C|+|B\setminus C|\big)\le 6 .
$$

Only $|C|=2$ could violate this inequality. At the missing index $i$, membership in both $A$ and $B$ would force a match from the cross agreement at $i+1$. In all cases $U\le R$.

For $D=1$, new is unanimous wrong, $|A|\le1$, and $U=3+2|A\setminus C|$. The new endpoint releases. A correct old release gives $R=6$. Otherwise at least one old vote differs from the new consensus, forcing review on its reverse arm, its two old-majority mixed arms and the old endpoint. If $U=5$, two old votes agree on a different wrong answer, forcing review on all three old-majority mixed arms and at least two reverse arms. Thus $4\le R\le7$, $3\le U\le\min(R,6)-1$. Swap groups for $D=-1$. Averaging and using $E|D|\ge d$ proves the bounds.

The following vertices, with truth 0, prove attainability. For a given $d$ mix the $D=1$ and $D=0$ polygons in proportions $d,1-d$. Their upper edges both bend at $R=6$. Swap groups as needed.

| $D$ | $(R,U)$ and one old/new row for each vertex |
|---|---|
| 0 | $(0,0)$ 000/000, $(6,6)$ 111/222, $(8,6)$ 011/221, $(8,0)$ 001/102 |
| 1 | $(4,3)$ 011/111, $(6,5)$ 112/222, $(7,5)$ 011/222, $(7,3)$ 001/222 |

## A stronger uniform bound for a three-valued score

**Reverse one cycle.** Use $M_i=(X_i,X_{i+1},Z_i)$ and $R_i=(Z_i,Z_{i-1},X_i)$, indices modulo three. Now both cross edges of each mixed panel reappear on the other side. Alternatively sample all nine triples uniformly within each mixed stratum. Give $O,N$ probabilities $p/2$ each and $M,R$ total probabilities $(1-p)/2$ each, with $1/5\le p\le1/2$.

For a valid equal pair let both $F$ and $G$ equal $f$. On every other pair, including invalids, put $F=c$ and $G=k$. Define the following quantities on handoffs and put both to zero on releases.

$$
 A=\operatorname{avg}_{i<j} F(X_i,X_j),\qquad
 T(a,b,z)=\frac{G(a,z)+G(b,z)}{2}-F(a,b) .
$$

Use the analogous $A$ for new. These are scores before applying the orientation sign $\sigma=+1$ on $O,M$ and $-1$ on $N,R$. For any constants $c,k$, cancellation gives
$E_O A-E_N A+E_M T-E_R T=\Delta$. The mixed expectations average the random choice of triple within stratum.

For the three-valued gate choose $c=(3p-1)/2$, $k=p$. On an escalated endpoint the possible values are $p,2c/3,c$, all in $[-p,p]$. A valid equal majority pair gives mixed differences $p$ or $p-1$ on handoff. Otherwise at most one cross pair matches on a valid answer, so $1/2-p\le T\le1-p$. Define $L=\sigma A/p$ on endpoints and $\sigma T/(1-p)$ on mixed panels. Independently return $S=\operatorname{sign}(L)$ with probability $|L|$ and zero otherwise. Thus

$$
 ES=\Delta/2,\qquad q=P(S\ne0)\le h,\qquad
 \operatorname{Var}(2S)=4q-\Delta^2\le4h-\Delta^2 .
$$

Using $2L$ directly reduces or preserves variance. The randomization gives an exact conditional sign test. The slope $1/2$ is maximal among bounded handoff-only scores with $|S|\le1$ and $ES=\lambda\Delta$ on all laws. Place one correct vote uniformly among six otherwise identical wrong votes. Each such row has $|D|=1$, so $E|S|\ge|\lambda|$ by applying the identity to point masses. Any selection of at most three roles reviews at most half the time on this mixture. Dilution by unanimous rows makes reviews arbitrarily rare.

For truth 0 and $p=1/3$, the original score has $q=0$ on 000/001 while the new gate has $q=1/9$. On 111/222 the respective variance coefficients are $16/3$ and $8/3$. Mix either example with all-correct rows to preserve the ordering at low handoff. Even at the same actual $h$, the original gate can be better on populations with very few repeated wrong answers.

**Clock and inference.** For either independent gate write $ES=\lambda\Delta$. At fixed $n$ the nonzero count is binomial with probability $q$. Conditional on $m>0$ nonzeros, positives are binomial with parameter $(1+\lambda\Delta/q)/2$. At zero contrast this gives an exact null test, with no decision for $m=0$. A confidence interval for the conditional sign parameter alone does not give a rate interval for $\Delta$ without accounting for $q$. Neither fixed arm totals nor reassigning the same source bank gives this iid law. With a target of $m$ nonzeros, expected arrivals are $m/q$ and expected reviews $mh/q$ when $q>0$. Neither is a hard budget. At fixed $n$, these triple designs use $3n$ votes and expect $nh$ routine reviews, which can differ between assignments. No cap on absolute wrong releases follows from a review cap.

## Exact low-handoff variance bound

Here $h$ is a **population cap on the marginal handoff probability of every triple** among the 20 possible triples. A cap on the allocation-weighted average alone is weaker. For at least three valid answer classes and $0<h\le15/47$ the exact minimax variance among universally unbiased estimators on this class is $V_*(h)/n$, where

$$
 V_*(h)=\frac h9\left(5\sqrt{1-h}+\sqrt{1+5h/3}\right)^2 .
$$

The same coefficient bounds regular local estimation at the worst null. Optimal finite-sample decisions among biased rules remain a separate question. The upper bound allows any alphabet, including invalids. A binary-only model need not attain the lower bound.

| Cap $h$ | $V_*$ | $4h$ | Optimal endpoint mass $p$ |
|---:|---:|---:|---:|
| 0.05 | 0.194322881 | 0.20 | 0.512648868 |
| 0.20 | 0.703584198 | 0.80 | 0.538270534 |

### Achievability

Use the reversed or fully mixed design above with new constants. Put

$$
 v=\sqrt{\frac{3(1-h)}{4(3+5h)}},\quad
 u=\frac{hv}{3(1-h)},\quad
 c=3/4-u/2-v,\quad k=1/2+u,\quad
 x=(1+2c)/3,\quad p=\frac{x(1-h)}{x(1-h)+v}.
$$

Use the stated arm probabilities, with this $p$ replacing the earlier gate's choice. Take the sample mean of $\sigma\,2(A-hx)/p$ on endpoint draws and $\sigma\,2(T-u)/(1-p)$ on mixed draws **over all arrivals**. A release still sets $A$ or $T$ to zero before subtracting the fixed center. Both center terms cancel in expectation. This continuous score targets $\Delta$ directly.

Let $e$ average the two endpoint review probabilities and $m$ average the two mixed-stratum review probabilities. We only need $e,m\le h$ for this upper bound. On the stated range $1/3\le v\le1/2$, $0\le u\le5/96$ and $0\le c\le1$. As $0\le A\le x$ on handoff, the endpoint centered second moment is at most $x^2[(1-2h)e+h^2]$. On mixed handoffs with valid equal majority pair, $T-u=\pm1/2$. On other mixed handoffs the cross average ranges from $k/2$ to $(1+k)/2$, so $v-1/2\le T-u\le v$. Every escalated endpoint has at least two of three pairs lacking valid agreement. A uniformly drawn majority pair thus fails valid agreement with probability at least $2e/3$, which necessarily triggers handoff.

Consequently the per-arrival second moment is bounded by

$$
4\left\{\frac{x^2[(1-2h)e+h^2]}p+
\frac{u^2+(1/4-u^2)m-(2/3)(1/4-v^2)e}{1-p}\right\}.
$$

The coefficient of $m$ is positive. The coefficient of $e$ has the sign of
$x(1-2h)-16hv/9$. This expression decreases to $347/13536>0$ at $15/47$. Indeed $v'=-4v/[(1-h)(3+5h)]$, $u'\ge0$, $x'\le4/9$, $x\ge1/3$, and $(hv)'>0$. Substitution of $e=m=h$ gives $V_*$ and hence variance at most $(V_*-\Delta^2)/n$.

### Matching lower bound

Use three valid labels with initial truth 0. Take the following null masses with half in each orientation. A derivative $b$ means adding $b\theta$ to the displayed orientation and subtracting $b\theta$ from the swapped one. Uniformly permute roles within each group and uniformly permute answer names jointly with the truth. Set $s=h(1-2v)/3$ and $t=h(2v/3-2/9)$, both nonnegative.

| Old | New | Null mass | Derivative $b$ |
|---|---|---:|---:|
| 000 | 111 | $s$ | $s/(4v)$ |
| 111 | 222 | $t$ | 0 |
| 112 | 122 | $h$ | 0 |
| 000 | 000 | $1-10h/9$ | 0 |
| 111 | 112 | 0 | $-h$ |

The last row is a limiting direction. First use a slightly smaller cap $h'<h$ throughout the table, mix the null with a small symmetric full-support distribution, then perturb in the displayed direction for sufficiently small $|\theta|$. These are valid local laws inside the cap. Let contamination tend to zero before $h'\uparrow h$. Every zero-probability observed cell in the limit also has zero derivative. The null contrast vanishes and $\Delta'=2h+s/(2v)$.

For an old endpoint the split probability is $h$, with log-likelihood derivative $1$. A release has derivative of its log probability $-h/(1-h)$. For an old-majority mixed panel the corresponding limiting cells are

| Signal | Probability | Log derivative |
|---|---:|---:|
| Release | $1-h$ | $-h/[3(1-h)]$ |
| Majority pair correct | $s/2$ | $1/(2v)$ |
| Majority pair wrong, singleton correct | $s/2$ | $-1/(2v)$ |
| Majority pair wrong, singleton different wrong | $2hv/3$ | $-1/(2v)$ |
| Majority pair different wrong answers | $2h/3$ | $1$ |

For instance 112/122 yields a split pair with probability $2/3$ and a wrong equal pair with different wrong singleton with probability $2/9$. The latter combines with $t$ to give $2hv/3$. The signed 111/112 direction supplies the split-pair derivative $2h/3$ and slopes $-h/3$ on each of release and wrong equal pair with different wrong singleton. Random permutations make the individual visible cells within each displayed row equiprobable. New-majority arms reverse the derivatives.

Every triple therefore has Fisher information $I=h/(1-h)$ in the limit, by summing probability times squared log derivative. A smaller panel can be simulated by dropping votes since its handoff forces its containing triple to escalate. Even choosing panels adaptively from earlier arrivals gives at most $nI$ limiting information, since successive conditional scores have mean zero. For any unbiased estimate the covariance with the total score is $\Delta'$. Cauchy–Schwarz gives variance at least $(\Delta')^2/(nI)=V_*/n$ in the worst case. The same score direction gives the regular asymptotic lower bound by the influence-function covariance identity. This proof leaves within-arrival adaptive querying, audits of releases and label-only budgets open.

The null concentrates shared errors on escalations. Both endpoints can nevertheless release very few wrong answers. With the displayed all-correct filler the limiting wrong rate per arrival at either endpoint is $s/2+t=h(6v-1)/18$, about 5.03 per 1,000 at $h=0.05$ and 14.71 per 1,000 at $h=0.20$. Replacing the filler with a shared wrong consensus would leave every observed cell probability unchanged.

## Reproduction

From the repository root run

```sh
artifacts/reviewer/expansion/venv/bin/python studies/escalation_audit/reviews/sparse_referee.py
```

[The checker](sparse_referee.py) enumerates 3,263 six-vote states up to renaming wrong answers, including invalids. It verifies all raw envelope vertices and constraints, both cancellation identities, the score bounds, and full signal-cell slopes for all 20 triples. The standard-library functions `certificate(h)`, `check(h)` and `check_gates()` expose the parameters and checks.
