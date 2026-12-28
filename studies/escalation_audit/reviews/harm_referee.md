# The cost of mixing panels during an audit

Independent mathematical review, 28 December 2026 UTC. [Executable checks](harm_referee.py) use constructed rows only. These are exploratory results under the [EA1 protocol](../plan.md).

**Verdict.** The sharp worst-case excess is $2m/9$ per arrival at mixed share $m$. It falls to $2mh/9$ when each endpoint hands off with probability at most $h$. For a fixed schedule these prices give an exact variance frontier under an excess budget. A rule that learns from previous handoffs can beat that frontier under an average budget. The audit can also estimate its excess without observing the truth on automatic releases.

## Loss and scope

There are two disjoint triples of roles, old $O$ and new $N$. Each arrival has six potential votes and a single fixed correct answer. Assign a live triple $J$ independently of these values. All three votes must be valid and identical to release, and every such consensus releases. Disagreement or invalidity always triggers a handoff. Let $H_j$ indicate a handoff and $W_j$ an incorrect automatic release. For assignment probabilities $p_j$ set

$$
F=\sum_j p_j W_j-\tfrac12(W_O+W_N),\qquad R=E F,\qquad
m=1-p_O-p_N.
$$

The comparator flips a fair coin between the endpoints. $R$ counts net extra errors per arrival during the comparison. It can be negative. A safety guarantee against the incumbent alone would need a different comparator. The positive part of an individual assignment's excess, absolute risk, review cost and later decisions are separate quantities. Shared voters, assignment-dependent responses, additional abstentions on unanimous cases, and screening the current item before assignment can change the problem.

## Sharp prices

Give each endpoint probability $(1-m)/2$ and each of the 18 mixed triples $m/18$. On **every** row,

$$
F\le (2m/9)H_OH_N.
$$

If both endpoints release, the mixed arm cannot introduce a new wrong consensus. If just one releases, a mixed error must copy that endpoint's wrong answer. At least one other vote differs from that answer. Each role appears in half the mixed draws, so the mixed error chance is at most half. This cancels the removed endpoint risk. If both hand off, each side has at most one valid equal pair. In either mixed orientation the pair must be that pair, and at most two of the three singletons can match. This bounds **all** mixed releases, including correct ones, by $2/9$.

For the lower bound take truth 0 and give each endpoint two 1s and one 0. Independently randomize the position of each 0. Every fixed mixed triple sees three 1s with probability $(1/3)(2/3)=2/9$. Neither endpoint releases. This one population works for every assignment with that mixed share. Two valid answers suffice. Diluting the witness with unanimous correct rows establishes the other sharp prices below. Write $h_L$ for a ceiling on the live design's handoff probability.

| Population restriction | Minimum over fixed designs of the maximum $R$ |
|---|---:|
| None | $2m/9$ |
| Each triple, each endpoint, or the average of the two endpoints has handoff probability at most $h$ | $2mh/9$ |
| Only the live handoff probability is at most $h_L$ | $(2m/9)\min\{1,h_L/(1-2m/9)\}$ |

For the final row, the stated design hands off with probability at least $1-2m/9$ whenever both endpoints hand off. The witness has this exact live rate on every design with share $m$. The class in the final row thus depends on the design. An observed sample proportion does not establish any population ceiling.

## Variance at a fixed safety budget

Let $b$ be an allowed **per-arrival** excess in probability units, required uniformly over the population class. For a schedule drawn independently of all arrivals, use its actual mean arm shares. On an iid population the witness forces the mean mixed share to be at most

$$
c=\min\{1,9b/2\},\qquad
c_h=\min\{1,9b/(2h)\}\quad (h>0)
$$

in the unrestricted and every-triple-capped games, respectively. Uniform designs at any share up to the cap suffice. The lower bounds in the linked variance proofs allow this expected exposure restriction. Their symmetric attaining designs also satisfy the excess restriction. Thus the following are exact minimax variance coefficients for unbiased estimation of $\Delta=E[W_N-W_O]$ with $n$ iid arrivals. Divide the coefficient by $n$ for variance.

| Information available | Population class | Coefficient |
|---|---|---:|
| Three votes only | Unrestricted | [Exposure frontier](exposure_referee.md) $K(c)$ |
| Completion only on handoff | Unrestricted | [Completion frontier](completion_referee.md) $V(c)$ |
| Three votes only | Every triple capped at $h$ | [Joint frontier](joint_referee.md) $K(h,c_h)$ |

At zero budget, positive $h$ allows conflicting unanimous endpoints with unobserved truth and the fixed design loses identification. At $h=0$ for **every triple**, all six votes coincide and $\Delta=0$. The every-triple variance result cannot be substituted under just an endpoint or overall handoff limit. Different laws can maximize excess and variance. These are simultaneous uniform guarantees, without a claim that the worst cases coincide.

For example, a budget of one additional error per 1,000 permits $c=.0045$ without handoff restrictions. Both variance coefficients are then $222.222\ldots$. Under a known 5% ceiling on each triple, the same budget permits $c_h=.09$ and the strict coefficient is $5/9$. A 10% mixed share on that class costs at most 1.111… extra errors per 1,000 and has strict coefficient $.5$. For [exact simulation of a half-paired ternary score](completion_referee.md#exact-simulation-and-its-limit), conflicting releases require $m\ge1/2$. The best fixed worst-case excess is therefore $1/9$, or $h/9$ on the capped class for $h>0$. These prices concern auditing an endpoint comparison. They do not establish a service threshold or a direction of effect.

### Why unconditional budgets with past adaptation differ

The substitution above also works if the **next** assignment after each history must be safe against every candidate law. With only an overall expectation requirement, an adaptive policy can do better.

Use independent two-arrival blocks. Draw a fair endpoint first. On the second arrival use the balanced uniform design with $m=1/3$ after a release and $m=1/6$ after a handoff. Write $q=E(H_O+H_N)/2$. The average excess per arrival in the block is at most

$$
\frac q9\left(\frac{1-q}{3}+\frac q6\right)
=\frac{1-(1-q)^2}{54}\le\frac1{54}.
$$

Estimate $\Delta$ using the **second arrival only**, with the [strict exposure score](exposure_referee.md#statement-and-upper-bound) at its chosen mass. The conditional mean is $\Delta$ for either first decision. The linked second-moment bound at $m\le1/3$ is $1/m+q[1/(1-m)-1/(2m)]$. Thus the block's second moment is at most

$$
3+3q-\tfrac95q^2
=\tfrac{17}4-\tfrac95(q-5/6)^2.
$$

Averaging blocks gives variance at most $8.5/n$ for even $n$. The fixed-schedule price at $b=1/54$ implies $c=1/12$ and coefficient 12, even with completion. This strict improvement rules out interpreting the fixed-schedule frontier as the answer for adaptive expected safety. The block construction provides an upper bound for that wider problem.

## How many mixed triples are necessary?

For $m>0$ use **conditional mixed probabilities**. Let $u_{ij}$ refer to an old pair omitting old $i$ with singleton new $j$, and $v_{ij}$ to singleton old $i$ with a new pair omitting new $j$. Let $r_i=\sum_j u_{ij}$, $c_j=\sum_i v_{ij}$ and $U=\sum_i r_i$, $V=\sum_j c_j$. Thus $U+V=1$. On the nine witness rows the conditional probabilities of a mistake are

$$
g_{ij}=r_i+c_j-u_{ij}-v_{ij}.
$$

They average $2/9$, so **all nine must equal $2/9$** for any minimizer. Dilution gives the same necessity under a positive handoff cap.

### Twelve for the rowwise guarantee with balanced endpoints

For $F\le(2m/9)H_OH_N$ and $p_O=p_N=(1-m)/2$, every role must appear half the time among mixed draws. Indeed, put a single 0 in that role and five 1s elsewhere with truth 0. Avoiding the dissenter has probability at most half. All six inclusion probabilities sum to three. Since a mixed arm contains $1+U$ old roles on average, $U=V=1/2$.

The chance of avoiding old role $i$ is $f_i=V-\sum_j v_{ij}+r_i$. Summing $g_{ij}$ over $j$ gives $r_i+f_i=2/3$, so $r_i=1/6$. The new-side calculation gives $c_j=1/6$. Equivalently,

$$
u_{ij}+v_{ij}=1/9,\qquad
\sum_j u_{ij}=\sum_i u_{ij}=1/6
$$

where the last two equalities apply to each row and column. These conditions suffice. The single-dissenter proof controls rows with one endpoint releasing. If both hand off and their valid repeated pairs have the same token, $g_{ij}$ applies. If the repeated tokens differ, the two possible crossed matches weigh at most $u_{ij}+v_{ij}=1/9$. With only one such pair, its entire mass is at most $1/6$.

Each of the nine cells needs positive mass. Each row of $9u$ sums to $3/2$, so each row needs at least one fractional cell. Each such cell uses two arms. The minimum of 12 is attained by

$$
18u=\begin{pmatrix}2&1&0\\0&2&1\\1&0&2\end{pmatrix},
\qquad 18v=2\mathbf1-18u.
$$

Here $\mathbf1$ is the all-ones matrix. Count the two live endpoints separately when $m<1$.

**Unequal endpoint weights.** The avoidance probabilities for old and new dissenters have upper bounds $(1/2-p_N)/m$ and $(1/2-p_O)/m$. The two side averages sum to one and their upper bounds also sum to one, forcing the avoidance probabilities to be constant within each side. The same calculation gives $r_i=U/3$, $c_j=V/3$, $u_{ij}+v_{ij}=1/9$, and
$$
p_O=1/2-m(1+U)/3,\qquad p_N=1/2-m(1+V)/3.
$$
Nine mixed arms suffice through $m=9/10$. Put $9u$ equal to the identity matrix and fill the complementary cells with $9v=1$. Then $U=1/3$, both endpoint weights are nonnegative, and every aligned or crossed split meets the bound. With only one repeated pair, at least one singleton must fail to match, so the error chance is bounded by the corresponding $g_{ij}$. Above $9/10$, nonnegative endpoint weights force $1/3<U<2/3$. Each row of $9u$ then sums to the noninteger $3U$, restoring the 12-arm minimum.

### Seven for the plain minimax value

With at least three valid answers consider the two crossed splits, old majority 1 with singleton 2, new majority 2 with singleton 1, truth 0. Both hand off and mixed error has probability $u_{ij}+v_{ij}$, hence this is at most $2/9$. Write $a_i=9r_i$, $b_j=9c_j$. The matrix $S=9(u+v)$ has entries $a_i+b_j-2\in[0,2]$ and $\sum_i a_i+\sum_j b_j=9$.

At most six arms would require at least three zero cells. Zeros form a rectangle of minimum rows crossed with minimum columns. A two-by-two rectangle forces the remaining row and column parameters to sum to five, producing a forbidden entry of three. Otherwise there is a whole zero column or row. By symmetry take a zero column. Its $b$ is zero, so every $a_i=2$. The other two $b$ values sum to three and both are positive. There are exactly six nonzero cells. With only six arms every cell must belong wholly to $u$ or wholly to $v$. Each positive column needs exactly one $v$ cell. These cannot lie in the same row since every row needs $9u$ mass two. The two affected rows would then each require a different column of weight two, impossible.

Seven suffice with balanced endpoints. Take

$$
9u=\begin{pmatrix}0&0&1\\0&0&1\\0&2&0\end{pmatrix},\qquad
9v=\begin{pmatrix}0&1&0\\0&1&0\\1&0&2\end{pmatrix}.
$$

Aligned and crossed splits satisfy both bounds above. Rows with just one repeated pair cause at most $2/9$ conditional mixed error when both endpoints hand off. The largest avoidance chance is $5/9$, so one endpoint handing off can incur $m/18$ excess. Hence $F\le (m/9)(H_O+H_N)$, sufficient even with an average endpoint handoff ceiling. This design fails the stronger rowwise guarantee. There is no variance-optimality claim for seven arms.

**Binary exception.** With just one possible valid wrong token the crossed-wrong constraint drops out. Six arms suffice for the plain value. Put $9u$ and $9v$ entirely in their last rows, with respective entries $(1,1,1)$ and $(2,2,2)$. Then $g_{ij}=2/9$ everywhere. When both endpoints hand off, the wrong-vote sets are contained in an aligned split. With just an old or just a new handoff, the maximum avoidance chances are respectively $2/3$ and $4/9$. This also suffices under separate endpoint caps.

Five arms would require at least four zero cells, hence a two-by-two zero block. After permuting indices let the row parameters be $(a,a,A)$ and columns $(b,b,B)$ with $a+b=2$. Write $x=B-b$ and $y=A-a$. Then $x+y=3$ and
$$
S=\begin{pmatrix}0&0&x\\0&0&x\\y&y&3\end{pmatrix}.
$$
Necessarily $x\ge a$ and $y\ge b$. At the bottom-right cell the row and column margins require positive masses $1+x-a$ and $1+y-b$ in $9u,9v$. If $x,y>0$, the five positive cells therefore use at least six arms. If $x=0$ or $y=0$, the three positive cells all split in the proportions of the displayed six-arm design or its swap.

### Which supports still attain the variance bound?

The 12-arm allocation preserves the [completion proof](completion_referee.md#upper-bound). When an endpoint releases, the total mixed release masses in each orientation depend only on the margins of $u,v$, which match the dense design. When both hand off, even the total mixed release chance is at most $2/9$, below the $1/3$ used there.

For the [strict exposure score](exposure_referee.md#statement-and-upper-bound) on 12 arms a change to the cross-pair weights is essential. On each mixed arm the two majority roles define two cross edges with the singleton. Give weight $1/4$ to the edge whose majority role, if omitted instead, would produce a zero-mass arm in that orientation. Give $3/4$ to the other edge. For each old-new edge the total weights under the two orientations now agree. In units of $1/18$ each side contributes $3/4$ when the corresponding $18u$ entry is 0 or 2, and $3/2$ when it is 1. Thus all cross terms still cancel. Same-side margins and both centering cancellations are unchanged.

Use $v$ here for the scalar in that score. On a majority pair lacking valid agreement the centered unsigned mixed value is $v$, or $v-\lambda$ when a cross edge of weight $\lambda$ matches on truth. For $v\ge3/8$ all have absolute value at most $v$. This proves attainment from mixed mass $69/119$ through $3/4$. At $v=1/4$ write the rowwise second moment as $A/(1-m)+B/m$. The [checker](harm_referee.py) enumerates all 3,263 patterns, verifying $B\le1$ and $\min_{A>0}(1-B)/(A+1-B)=1/4$. Hence the modified score also attains the optimum through $m=1/4$. The dense uniform design works throughout.

**A reason to keep all 18 at $m=1/3$.** Suppose a single-arrival strict score is unbiased on every law, has worst variance at most 3 and attains minimum worst excess. Three valid answers suffice for the following necessity argument. Randomly permute role indices within sides and answer names including truth, swap sides fairly and reverse the score sign on swap. Average the resulting score conditional on the observed transcript. The assignment is now uniform within type, though the original assignment may be sparse. On each symmetrized row orbit $E D=0$, so the second moment before averaging is at most 3. Jensen's inequality preserves this bound. Whenever the averaged score attains 3 on an orbit, the underlying scores agree exactly on every supported observation there.

Use signs positive on old-majority panels and negative on new-majority ones. In the following calculations scores have this sign factored out. On $000/111$ the endpoint release score cancels in the mean. The mixed probability is $1/3$ and the required mean is one. Equality in the second-moment bound forces zero endpoint release scores and signed mixed scores $+3$ on a correct pair opposing a wrong singleton, $-3$ on a wrong pair opposing a correct singleton, before applying the orientation sign.

Let $E,A$ be endpoint scores on $112,011$ with truth 0. Use $C$ on mixed release, $B$ on a wrong pair opposing a different wrong singleton, $U,W$ on a split wrong pair with singleton matching one member or correct respectively, and $T,L$ on a pair $01$ with singleton 1 or 0. Direct substitution gives the following constraints. The [checker](harm_referee.py) also counts all these signal multiplicities.

1. On $000/112$ unbiasedness and the second-moment bound give $6E+2W=12$ and $6E^2+2W^2\le18$. Thus $E=W=3/2$.
2. On $111/112$, $2U=9+B+C$. Averaging the moment bounds on $112/112$ and $112/122$ gives $18E^2+3(B^2+C^2)/2+6U^2\le81$. Therefore $B^2+C^2+(9+B+C)^2\le27$, forcing $B=C=-3$ and $U=3/2$.
3. On $111/011$, $6A-C+2T=15$ and $6A^2+9+3C^2+2T^2\le54$. Hence $A=T=3/2$. On $000/011$, $6A-C+2L=9$ gives $L=-3/2$, also saturating its moment bound.

All displayed orbits attain the moment bound. The values therefore apply to every originally supported version of these cells. Return to the original design. On $000/000$, unbiasedness forces $U_{\rm mass}=V_{\rm mass}=1/2$, where these are the two mixed orientation shares. On $111/011$ with correct position $j$ the mean is $-3p_N/2-3/4+3c_j/2=-1$. Consequently $c_j$ is constant, so $c_j=1/6$ and $p_N=1/3$. Swapping sides gives $r_i=1/6$ and $p_O=1/3$. Minimum harm implies $g_{ij}=2/9$, giving $u_{ij}+v_{ij}=1/9$ and uniform remaining margins. Finally on $011/011$ with correct positions $i,j$, the forced score has mean $u_{ij}-v_{ij}$. Its target is zero. Thus $u_{ij}=v_{ij}=1/18$ on all cells. This necessity concerns one-arrival scores and their iid averages. It does not assert the same support requirement for every multi-arrival estimator.

## Estimating concurrent excess from the audit itself

Take the balanced 12- or 18-arm mixed design, at least three possible valid answers and $0<m<1$. The following table gives the **smallest possible upper bound on a single-arrival unbiased score for $R$**. This is a separate estimand from $\Delta$. Bounding a score from above is useful for controlling the effect of a single positive contribution. It does not establish a concentration interval by itself.

| Available information | Unrestricted scores | Scores fixed at zero on release |
|---|---:|---:|
| Strict triple | $m/3$ | $m/(3-m)$ |
| Full completion on handoff | $2m/9$ | $2m/(9-2m)$ |

**Strict estimator.** For a pair use $f=1$ on valid wrong agreement, 0 on valid correct agreement, and $-d$ otherwise. On endpoint handoff let $T$ be the average $f$ for its three pairs. On mixed handoff let $T$ be $f$ for the majority-side pair only. Set $T=0$ on releases without accessing the answer. Use

$$
Z_E=\frac m{1-m}(T-a),\qquad Z_M=a-T.
$$

Before multiplying by the handoff indicator, both pair averages agree in expectation because the majority-pair margins are uniform. A release removes precisely its own $W_j$. Thus $E[Z\mid\text{row}]=F$ and the constants cancel. On a failed endpoint at most one pair agrees validly, so $T\le(1-2d)/3$ for the choices below. Set $(a,d)=(m/3,0)$ for unrestricted scores, or $(0,m/(3-m))$ for zero on release. These attain the stated upper bounds.

To see necessity let $z$ be any upper bound. Use the all-wrong conflict $111/222$ with truth 0 and randomly exchange names 1 and 2. Compare with the similarly permuted $111/111$. Endpoint transcripts have identical laws. The required mean changes by $-m$, so on a mixed transcript with an agreeing wrong pair opposing a different wrong singleton the average score must be at most $z-1$, or $-1$ for zero release scores. Now use $112/112$, independently shuffle positions and randomly exchange the names. Each mixed arm releases with chance $2/9$, and with chance $1/9$ it shows exactly that opposing wrong transcript. This uses the restriction to three votes. Since $F=2m/9$ in expectation, $2m/9\le z-m/9$, or $2m/9\le (1-m/3)z-m/9$ with zero releases. Both lower bounds follow.

**Completion estimator.** On release return $a$ on a mixed arm and $-ma/(1-m)$ on an endpoint. Use $a=2m/9$ for unrestricted scores, zero otherwise. On a completed handoff compute $F$, the total handoff probability $q$ over possible arms and the assignment-weighted sum $r$ of the release scores on arms that release. Return $(F-r)/q$. On $q=0$ every supported arm releases the same answer and $r=F=0$. Thus the conditional mean is $F$.

When both endpoints hand off, mixed releases have total mass $u\le2m/9$, so the handoff score is at most $u(1-a)/(1-u)$. When one endpoint hands off, $F\le0$, $q=1/2+\delta$ and $r=-a\delta$ for $\delta=m/2-u\ge0$, giving a score at most $a$. On conflicting unanimous endpoints the score is $a-(W_O+W_N)/2$. These verify the table. The shuffled split witness has mean $2m/9$ and handoff probability $1-2m/9$, proving both lower bounds. The zero-on-release estimator also works at $m=1$ when $q=0$ implies all six votes agree by overlap of the supported triples.

For unrestricted scores the strict construction lies in $[a-1,a]$ through $m=3/4$, and the completion construction through $m=9/11$. With at least three valid answers, unit width is minimal on those ranges. The comparison of an all-wrong conflict versus common agreement above forces a mean difference of one conditional on mixed assignment. The negative endpoint control becomes large as $m$ approaches one. Budgeting only the positive tail would conceal that cost. The [final adversarial review](final_referee.md) found a narrower binary score. The three-class conflict witness cannot be transplanted to that case.

## More than three voters

For disjoint $k$-voter endpoints and a blind live panel of size $k\ge3$, the sharp excess is $m(k-1)/k^2$, multiplied by $h$ under the same handoff caps. With one randomly located dissenter on each side, a panel using $i$ old roles and $k-i$ new roles releases a shared wrong answer with probability $i(k-i)/k^2$. The minimum occurs only at $i=1,k-1$. Equiprobable orientations using a uniform $(k-1)$-subset and uniform opposite singleton attain it. Every role is included with probability one half. On a joint handoff, each side can supply at most one valid agreeing $(k-1)$-subset, with at most $k-1$ matching singletons.

For the rowwise refinement with balanced endpoints, the same matrix proof uses $g_{ij}=(k-1)/k^2$ and $\sum_j g_{ij}=(k-2)r_i+f_i$. It forces $u_{ij}+v_{ij}=1/k^2$ and each margin of $k^2u$ equal to $k/2$. The minimum mixed support is $k^2$ for even $k$ and $k^2+k$ for odd $k$. Cycle a row of $\lfloor k/2\rfloor$ ones, one half if odd, and zeros to fill. Crossed majorities weigh at most $1/k^2$. For $k=2$ two different wrong names on each endpoint in random order give probability $1/2$ of matching, so the sharp unrestricted price with three or more valid names is $m/2$. A uniform opposite pair attains it. With binary answers the price is $m/4$.

## Reproduction

Run `artifacts/reviewer/expansion/venv/bin/python -B studies/escalation_audit/reviews/harm_referee.py` from the repository root. The standard-library script checks all 3,263 patterns up to wrong-name relabeling, including invalid votes, the balanced, unequal and binary support examples, strict cancellation and moment bounds, completion margins, seven tight signal profiles, 18 excess-score profiles on 101 rational masses, the adaptive counterexample and balanced constructions through $k=26$. The inequalities over continuous parameters are justified above.
