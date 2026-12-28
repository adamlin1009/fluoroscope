# EA1 independent identification review

**28 December 2026 UTC.** This is a mathematical review of the supplied design with synthetic checks only. All rates below are per arrival. Multiply by 1,000 for the study scale. The sign is new minus old. The finite partial-monitoring argument is a standard linear-algebra criterion. The threshold results below are deductions for this design. No priority claim is made.

## Verdict

A path of shared voters is a sharp universal criterion for unanimity. For a fixed number $t$ of permitted dissenters, replace “shared voter” by “at least $2t+1$ common voters with stable joint responses.” The resulting criterion is again sharp. With varying dissent budgets the analogous pairwise path is sufficient and can miss identifiable comparisons. A six-arm example below demonstrates this failure. Even perfect agreement of the visible vote distributions across arms cannot establish the required stability with truth.

## What the estimator observes

Condition on permitted covariates $X$ and standardize to one target population. In the full stability model an item has a single answer $Y$ and a potential vote $V_r$ for every role $r$. All role errors may be dependent. A stochastic response can be included as part of the potential state. Random assignment, independent of that state given $X$, has known positive probabilities. The only record consists of $X$, assigned arm $i$, the votes $V_i$ of its role set $R_i$, release or handoff $H_i$, and $Y$ precisely when $H_i=1$. There is no second arm, answer key for releases, or proxy that encodes the key. All visible votes include invalidity. A proof using a common potential vector also works when the relevant observed arm laws have such a coupling.

The unrestricted model allows a mixture of items with different truths at the same logged $X$. Each item still has a unique answer. A different information model arises if the **logged** $X$ determines truth exactly. With population conditional laws known, any positive conditional handoff probability then reveals that truth. Elsewhere all arms release almost surely. In that model universal identification holds exactly when the endpoints agree on every allowed joint profile on which all arms release. Sufficiency follows by conditioning on $X$. For necessity fix one such conflicting profile at an $X$ and change only its unseen truth. For two strict threshold arms the no-conflict test is $|R_i\cap R_j|>t_i+t_j$ by counting dissenters. Population identification at an exact $X$ offers no guarantee of finite-sample estimation on unique prompts.

## Edges and paths

Let $a_i$ be the released answer or a null action, $w_i=1\{a_i\ne\varnothing, a_i\ne Y\}$, and $W_i=Ew_i$. For a shared reference $g$ use its error $L_g$, with zero for an undefined reference. If every release equals $g$ then

$$
w_i=L_g-H_iL_g.
$$

Thus the edge $i\to j$ estimates $W_j-W_i$ by $E_i H_iL_g-E_j H_jL_g$. The two expectations use **all** arrivals in the respective arms. The weakest equality needed here is the common mean of $L_g$ after standardization. A common vote distribution without its association with truth is insufficient. Edge differences telescope.

Suppose arm $i$ requires at least $k_i>n_i/2$ matching votes, where $n_i=|R_i|$, $t_i=n_i-k_i$, and invalidity forces review. For a pair put $t=\max(t_i,t_j)$. If $s=|R_i\cap R_j|\ge 2t+1$, select any fixed $2t+1$ common voters. On each release their strict majority equals the released answer. Use zero loss when that majority is absent or invalid. This covers 4-of-5 with three shared voters. The mean of the group's majority loss must be stable. Joint stability of the group with truth is sufficient.

**A weaker condition fails.** Simultaneously conflicting releases can be impossible while the ranking remains unidentified. Old is unanimous on roles 1 and 2. New is 3-of-4 on roles 1–4. With probability $2/3$ votes are $(0,1,R,R)$ for a fair bit $R$. Truth is $R$ in one world and $1-R$ in the other. Old always hands off here and sees a fair truth. New always releases and sees no truth. On the remaining third votes are $(0,0,1,1)$ and truth is 1, so old releases incorrectly and new hands off. All logged laws agree, both arms hand off with positive probability, and contrasts are $-1/3$ and $+1/3$.

For disconnected **unanimous** designs there is an even simpler witness. Give the old component all votes 0 and the new component all votes 1. On this stratum change truth from 0 to 1. Add an identical positive-mass all-invalid stratum to both worlds. Every arm sees some labels and the preferred endpoint reverses. If each arm has at least two roles one may also mix in a common small random valid-vote stratum to generate disagreements.

### Exact two-arm criterion for other release rules

For any two deterministic policies on unrestricted product support, fix a common vote profile and vary the two arms' private votes freely. Collect **all** possible released answers from either arm. The contrast is universally identified exactly when this union has at most one answer at every common profile. The unique answer, or an undefined value if the union is empty, supplies the reference. Conversely, two different answers across arms can be realized simultaneously, so switching their hidden truth changes the contrast. If one arm can issue two different answers and the other never issues on this profile, mix the releasing arm’s two private completions equally. Fix the other arm's private votes. Let truth equal the releasing arm's answer or the other of its two answers. The reviewing arm sees the same balanced truth distribution in both worlds.

For $k\le n/2$ the convention for several qualifying answers matters. Suppose a valid panel releases precisely when **exactly one** of $M\ge2$ classes reaches at least $k$ votes. Define

$$
q(n,k,M)=1+\min\{n-1,\ M(k-1),\ 2(n-k)\}.
$$

The sharp two-arm requirement is overlap at least the larger of the two $q$ values. For $k>n/2$ this is the previous majority rule. A projection on $2(n-k)$ votes split evenly between two answers can be completed to either, while one more shared vote forces the released answer to be the shared majority. For $k\le n/2$, $q=\min\{n,M(k-1)+1\}$. At $q$ shared votes either the entire panel is seen or some shared count reaches $k$ by pigeonhole. On any release the shared plurality is therefore unique and correct as a reference. For necessity, among $q-1$ votes put $k-1$ in each of two classes and distribute the rest with every class at most $k-1$. This fits since $2(k-1)\le q-1\le M(k-1)$. Give all remaining votes to either chosen class to obtain two possible releases. Smaller projections inherit the ambiguity. In all cases a common unique plurality suffices for paths. The fixed-dissent connectivity theorem below concerns strict thresholds only.

## A cut theorem for strict thresholds

Let $C$ be any set of arms containing exactly one endpoint. Suppose for some integer $h\ge0$

- each arm in $C$ tolerates at least $h$ dissenters, and
- every pair crossing the cut shares at most $2h$ voters.

Then the contrast is **not universally identified**, even with full stability. For two arms this proves necessity of the $2\max(t_i,t_j)+1$ threshold by placing the more tolerant arm inside. For a common $t$ across all arms, choose $h=t$ and take a connected component of the graph of overlaps at least $2t+1$. This proves the claimed equivalence for every fixed dissent budget, including unanimity.

**Proof.** Restrict initially to two valid answers. Let $d$ be the total number of roles, necessarily at least $2h+1$. We construct a signed table $\nu$ on binary vote vectors. Spread mass $b_j$ uniformly over vectors of Hamming weight $j$, using only layers

$$
J=\{0,\ldots,h\}\cup\{d-h,\ldots,d\},
\qquad b_j=\frac{1}{\prod_{l\in J,\ l\ne j}(j-l)}.
$$

By the leading coefficient in Lagrange interpolation, $\sum_{j\in J} b_j p(j)=0$ for every polynomial of degree at most $2h$. The probability of a fixed pattern with $a$ ones and $b$ zeros within a uniform layer is $(j)_a(d-j)_b/(d)_{a+b}$, using falling factorials. Hence all marginals on at most $2h$ roles vanish, including the total mass. The lower layers have nonzero combined mass. Otherwise the polynomial interpolating 1 on the lower layers and 0 on the upper ones would have degree at most $2h$. Its derivative would have at least $2h$ distinct roots between adjacent equal values, impossible for a nonconstant polynomial of this degree. For $h=0$ the two values alone rule out a constant. Normalize the lower mass to 1, so the upper mass is $-1$.

For a role set $R$, let $P_R$ retain its marginal and replace the other coordinates by independent fair bits. These commuting projections satisfy $P_R P_S=P_{R\cap S}$. Set

$$
\mu=\left[I-\prod_{i\in C}(I-P_{R_i})\right]\nu.
$$

For an inside arm $P_{R_i}\mu=P_{R_i}\nu$. For every outside arm the projection is zero because each term of the expanded difference includes an inside projection and all crossing marginals vanish. This handles shared roles spanning several arms on each side of the cut.

Start with any strictly positive joint law on binary votes and truth. Perturb its cells $(v,1)$ by $+\epsilon\mu(v)$ and $(v,0)$ by $-\epsilon\mu(v)$, or reverse both signs. Small enough $\epsilon>0$ preserves nonnegativity. Vote probabilities stay fixed. Outside arms see no change even with truth. Every inside arm automatically releases 0 on lower layers and 1 on upper layers. Its escalated cells therefore stay fixed and its wrong-release probability changes by $\pm2\epsilon$. The contrast changes despite identical feedback.

To center the two worlds at zero even with unequal arm sizes, allow the stipulated invalid votes. There is an inside-endpoint-only role since that endpoint has at least $2h+1$ voters. Make only this role invalid and let all other voters be wrong, so only the outside endpoint is wrong. For the opposite direction make only an outside-endpoint-only role invalid if available. Otherwise the outside endpoint is a subset of at most $2h$ inside roles. Change $t_{\rm out}+1\le h$ of them from the wrong answer to the truth. The inside endpoint still releases wrongly and the outside one cannot. Mix a full-support base with whichever of these states offsets its contrast to zero before perturbing. This gives strict sign reversal and permits positive handoffs in every arm. The binary signed table embeds unchanged in a larger alphabet.

## Why individual stability does not establish a majority comparison

For strict thresholds, consider a weaker model allowing different joint response laws by arm but requiring agreement of every shared singleton and even every shared **pair** jointly with truth. The same distribution of truth applies in every arm. Then a comparison of distinct arms is universally identified exactly when both endpoints are unanimous and connected through unanimous arms.

If either endpoint tolerates a dissenter, use the preceding signed layer table with $h=1$ on that arm alone. Perturb the truth columns in opposite directions as before. Every shared one- and two-role marginal with truth is unchanged. All affected votes are automatic. The finite check uses two 4-of-5 arms sharing three roles and obtains contrasts $\pm1/64$.

If both endpoints are unanimous but disconnected among unanimous arms, mark every role in one endpoint's unanimous component. Use signed vote mass $\delta_{\mathbf1}-\delta_{\mathbf0}$ in its unanimous arms and zero in all other unanimous arms. In each nonunanimous arm, with $e_r$ the single-one vector, use

$$
\frac12\sum_{r\ {\rm marked}}
(\delta_{e_r}-\delta_{\mathbf0}-\delta_{\mathbf1-e_r}+\delta_{\mathbf1}).
$$

Every atom is automatic. For marked indicators $m_r,m_s$ the marginal at bits $(x,y)$ is $[(2x-1)m_r+(2y-1)m_s]/2$, including the unanimous-arm cases. All pair and singleton shifts therefore agree. Perturb the two truth columns as before around compatible positive laws. Only one endpoint's risk changes. Sufficiency follows directly from the unanimous edges. This argument requires arm-specific dependence to be allowed. A genuinely common joint law imposes stronger restrictions.

## Mixed thresholds can use more than paths

Here is a counterexample to necessity of the pairwise graph in the full stability model. Use seven roles $A_0,A_1,B_0,B_1,C_0,C_1,D$. Compare new $P$ with old $Q_0$.

| Arm | Rule | Roles |
|---|---|---|
| $P$ | 3-of-4 | $A_0,B_0,C_0,D$ |
| $H$ | 4-of-6 | $A_0,A_1,B_0,B_1,C_0,C_1$ |
| $Q_0$ | unanimous | $A_1,B_0,C_0,C_1$ |
| $Q_1$ | unanimous | $A_1,B_1,C_0,C_1$ |
| $Q_2$ | unanimous | $A_0,B_1,C_0,C_1$ |
| $Q_3$ | unanimous | $A_0,B_0,C_1$ |

The $Q$ arms all share $C_1$. Both $P$ and $H$ are isolated under the sharp two-arm criterion. For $u=(i,j,k)$ let $f_u$ be the error of the majority of $(A_i,B_j,C_k)$, with zero for invalidity or no majority, and $s_u=(-1)^{i+j+k}$. Let $g$ denote the error of $C_1$. Whenever $H$ releases, at most two dissenters leave at least one complete pair voting for the released answer. Switching the index for that pair leaves $f$ unchanged and reverses its sign coefficient. Consequently $F=\sum_u s_u f_u$ vanishes on every release of $H$.

Each triple except $000$ lies within some $Q_{j(u)}$. Fix one such arm per triple. On its releases $f_u=g$. Since $\sum_{u\ne000}s_u=-1$, we obtain the entirely observable expression

$$
W_P-W_{Q_0}
=E_H[H_H F]
-\sum_{u\ne000}s_u E_{Q_{j(u)}}[H_{Q_{j(u)}}(f_u-g)]
-E_P[H_P f_{000}]+E_{Q_0}[H_{Q_0}g].
$$

Here $H_H$ means the handoff indicator of arm $H$. The identity only needs the indicated reference means to transport across arms. Removing $H$ restores the preceding cut obstruction for $C=\{P\}$, $h=1$. This construction demonstrates identifiability. Its six-vote arm exceeds the pilot service cap, and its signed terms may have poor precision.

## Finite signal test and zero-mass cases

For a finite state space $\omega=(v,y)$ stack the one-hot indicators of each arm's possible feedback as rows of $M$, with one column per state. A population law $p$ reveals $Mp$ because every arm has positive assignment probability. The contrast vector $d=w_{\rm new}-w_{\rm old}$ is identified for **all** laws exactly when $d$ belongs to the row span of $M$. A row representation computes it. Conversely any direction in $\ker M$ that changes $d$ has zero total mass since the constant row lies in the span. Small perturbations of a positive law in both directions give identical signals and different contrasts. This is the global observability test for one contrast in finite partial monitoring. It needs no claims about online regret.

Equivalently, fix one reference truth $y_0$. For each other truth $y$, the vector $d(v,y)-d(v,y_0)$ must be a linear combination of indicators of specific **escalated** local vote patterns. Necessity follows by differencing the two truth columns. For sufficiency implement those indicators on labeled escalations for each $y$, then add $d(v,y_0)$, a sum of two vote-only terms. The check script solves these equations with rational arithmetic on binary and three-class states. For a restricted support lacking some $(v,y_0)$ use the original matrix directly.

For one known signal law $m$, let $S$ be the union of supports of all feasible laws satisfying $Mp=m$. Identification at $m$ is equivalent to $d_S$ belonging to the row span of $M_S$. Average one feasible witness for each state in $S$ to obtain a law positive throughout $S$, then apply the same kernel argument. Known structural zeros can therefore strengthen identification. A finite sample with no observations of a pattern does not establish a structural zero.

The largest possible ambiguity width over all observed signal laws is

$$
\max_{p,q\ \mathrm{laws},\ Mp=Mq} d^\top(p-q)
=2\min_b \|d-M^\top b\|_\infty .
$$

Indeed the difference of laws has $\ell_1$ norm at most 2. Conversely any kernel vector with that norm bound splits into equal positive and negative masses at most 1, and identical padding makes them laws. The equality follows from finite linear-program duality between the unit $\ell_1$ ball in the kernel and distance to the row span. This describes an information limit before sampling error. See [the endpoint bounds review](bounds.md) for the disjoint-arm case.

## Drift, false labels and what the logs can test

Write old $(A,C)$, new $(B,D)$ and bridge $(A,B)$, all unanimous. Denote role error means by $p_{r,i}$. The bridge expression minus true change is exactly

$$
(p_{A,O}-p_{A,\mathrm{bridge}})-(p_{B,N}-p_{B,\mathrm{bridge}}).
$$

For the following construction let $Y$ be fair within each row and $Z=1-Y$. Even the row identifier may be logged.

| Mass | Stable votes $(A,C,B,D)$ | Handoffs |
|---|---|---|
| 87% | $(Y,Y,Y,Y)$ | none |
| 10% | $(Y,Z,Z,Y)$ | all |
| 1% | $(Z,Y,Z,Z)$ | old only |
| 2% | $(Y,Y,Y,Y)$ | none |

The stable change is $+10/1{,}000$. In the last row only, let old produce $(Z,Z)$ while new and bridge stay unchanged. All single-arm feedback laws are identical to the stable world, including the voted answers and labeled handoffs. The actual change is now $-10/1{,}000$. The bridge expression stays at $+10/1{,}000$. Isolation of the named role is a design property. A comparison of its marginal vote histogram cannot certify it.

For a separate false-label example replace the 1% row by $(Y,Y,Z,Z)$. Only the bridge hands off there, receiving label $Y$. In a second world the row's true answer is $Z$ and the recorded label stays $Y$. All roles remain stable across arms. Again the change reverses from $+10$ to $-10$ per 1,000 with identical logs. In general let $\eta_i$ be the per-arrival probability within arm $i$ of both handoff and an incorrect label. The additional absolute bias is bounded by $\eta_O+\eta_N+2\eta_{\rm bridge}$ since a single binary loss can change by one and a difference by two. The example attains the bridge factor. Unmodeled missing labels permit similar failures. A known positive random labeling probability permits inverse-probability correction.

## Uncertainty with shared arms

Orient edges and use a matrix $D$ whose row has $-1$ at the tail and $+1$ at the head. For each arm $i$ form one vector $G_i$ of its contributions to every edge, with positive caught loss at a tail, negative caught loss at a head and zeros elsewhere. Then $\hat e=\sum_i\bar G_i$ estimates $DW$. Any fixed $u$ satisfying $D^\top u=e_{\rm new}-e_{\rm old}$ estimates the endpoint contrast by $u^\top\hat e$. With independent sources and fixed arm counts the covariance of $\hat e$ is $\sum_i \operatorname{Cov}(G_i)/n_i$. All within-arm cross-products matter, including when the same panel contributes several references. Fixed weights may be learned on separate development data. Counting paths as independent is unwarranted.

For complete random allocation of a fixed bank of $N$ items the exact covariance instead equals $\sum_i S_{G_i}/n_i-S_{\sum_i G_i}/N$, where $S$ denotes finite-bank covariance with denominator $N-1$. This follows by expanding the covariance of disjoint sample means, whose cross-arm term is minus the finite-bank cross-covariance divided by $N$. The last matrix ordinarily requires unobserved potential outcomes. Dropping it is conservative in the covariance order. Under common potential votes $u^\top\sum_i G_i$ is the itemwise contrast by telescoping. Under mean stability alone that last itemwise simplification need not hold. Correlated rows require independent source units and appropriate arrival weighting. An overidentifying cycle can expose inconsistency but cannot exclude drift consistent with every observed contrast.

## Recheck

From the repository root with Python 3.12, run

```sh
artifacts/reviewer/expansion/venv/bin/python -B studies/escalation_audit/reviews/observability.py
```

The [standalone script](observability.py) uses no input files. Exact elimination agreed with the graph theorem for 309 binary two-arm designs through size five and 1,365 three-arm contrasts for 3-of-4 panels on six roles. The unique-threshold extension passed 84 projection configurations and 692 binary or three-class two-arm designs. The signal test found the mixed example observable with $H$ and unobservable without it. Direct substitution checked all $5^7\times4=312{,}500$ profiles with four answers plus invalidity and four truths. Four-arm cut witnesses with $t=1,2,3$ gave identical logs at opposite contrasts of magnitude $1/56,3/352,1/192$. It also checked 248 pairwise extensions, the split case, the 4-of-5 failure and both $\pm10/1{,}000$ examples. These calculations are deterministic checks of the arguments, independent of empirical outcomes.
