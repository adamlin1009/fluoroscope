# Final adversarial review of the escalation audit

28 December 2026 UTC. I checked the arguments, reran seven constructed-data checks and wrote an [additional checker](final_referee.py). All checks used synthetic inputs. They assume the stated feedback and cannot validate the stability or quality of a live reference.

**Disposition.** The main numerical limits survive. Two qualifications affect the interpretation. The full excess score can need more information than the early comparison. The minimum width of an excess score depends on the number of possible wrong answers. The [harm review](harm_referee.md) now scopes its unit-width result to at least three valid answers.

## Which limits survive

* In the [three-vote comparison](minimax_referee.md) with at least three valid answers, the hard family makes each complete triple equivalent to one sign. The kernel is nonnegative because every observed cell has signed mass of magnitude at most its probability at zero. The polynomial normalization argument also handles interleaved observations. The randomized crossing at 10 per 1,000 is **139,534 iid arrivals**. The powers on either side of the crossing are 0.799999979120 and 0.800000692183. The first strict equal-tail crossing is 139,670. The size comparison requires the specified direction and null constraints. It supplies no guarantee at fixed panel quotas or with one common assignment per source.
* The strict coefficient $16/9$ and the [binary regular coefficient](efficiency.md) near 1.644350 refer to different law classes. I checked that a subset handoff persists in every superset, which makes the shorter-panel reduction valid. A purchased reference on an agreeing endpoint would break the hard experiment.
* The [joint cap proof](joint_referee.md) needs a handoff ceiling for every triple, including unassigned ones. In the lower bound the latent derivative initially places flow on empty rows. Adding a small, strictly feasible population with full support before taking a local limit repairs that issue. The program gives 0.5 at $(h,m)=(.05,.10)$ and about 0.2117109263 at $(.05,.25)$. No corresponding finite direction threshold follows by variance alone.
* For [completion](completion_referee.md), the fourth role depends only on live votes and independent randomness. The checker passes the rational coefficient identities and the slack second moments are below 1.546. This supports the unrestricted coefficient 1.549791061884. The five-query parity obstruction concerns exact reproduction of the thinned three-valued observation. It leaves the mean result intact. Both claims require stable potential votes even after referral.
* The [mixed risk bound](harm_referee.md) prices net wrong automatic releases against equal endpoint traffic. A fixed safety budget can be converted into a mixed share for a schedule independent of records. The adaptive two-arrival counterexample rules out extending this conversion to every policy safe only in expectation. A blended endpoint comparator also differs from retaining the incumbent.

## Information and accounting

With truth 0 and live old votes 011, compare 011/011 to 011/000. The early $D/q$ routine asks for new role 0, observes 0 and stops on both rows. The full excess scores $F/q$ are $2m/(9-2m)$ and zero, respectively. At $m=1/2$ this is $1/8$ versus zero behind exactly the same early transcript. Charge the full-completion procedure $3+3P(H)$ calls as in the separate `full_harm_calls` column. The two strict harm scores need no deferred responses.

For the [veto](../veto.py), all point-estimation comparisons finish the challenger on routine old escalations. Thus `extra_price` excludes their common charge of $.03P(H_O)$. The service loss change `loss_delta` includes that charge against old-only service. Matching a single expected cost on a bank neither matches every resource nor gives a hard spending cap. The one-sided partial bound needs no completion. Once a nonempty challenger subset agrees with a surviving incumbent release the hidden contribution cannot be positive. Skipping the subset altogether would remove that guarantee.

I enumerated the group lotteries on batches with group sizes 1, 2 and 3, including invalid votes, conflicting releases wrong on both sides, opposite signs within one group and an exact tie. For each logged partial challenge I ranged over all missing votes and permitted keys. The resulting sign probabilities matched `certify` and `minimal`. Direct enumeration also agreed on the label-buy certificates, prices and assignment SDs. A true tie stayed inconclusive under logical certification. In the separate [group betting test](../group_sign.py) a heterogeneous null with seven groups of size three and one of size two declared each direction once among 256 equiprobable assignments. The proof uses the common bound and independent group assignments. Its fixed-horizon expectation argument does not justify repeated looks.

### Equal prices, opposite rankings

Sharing a random assignment across linked rows can reverse the [independent-item veto comparison](veto_referee.md). Set truth to 0 and use six-digit vote vectors in old-then-new order. Take 111110, 000111, 111000, 000111, 111000, 000111 and 000111, followed by five copies of 000001 and four of 000000. The contrast is $+1/16$. Compare one challenger role on half the releases with all three on one third. Both use four calls and a quarter review per arrival in expectation, including completion.

| Assignment | Variance of estimated total with one on half | Variance with three on a third |
|---|---:|---:|
| Independent items | 11 | 14 |
| Pair the first six rows consecutively, ten singletons | 5 | 2 |

In the first pair the full design's two signed contributions cancel. The partial design gives pair total $-4$ with probability $1/6$, $2$ with probability $1/3$ and zero otherwise, adding four units of variance. The next two pairs cancel under either design. The only other nonzero row contributes variance one or two respectively. The item-level harmonic-mean criterion is valid under its independence assumption. For shared assignments the relevant variances are those of group totals.

## Sharp width of a score for excess harm

Here the target is $F$ in the [harm review](harm_referee.md), the expected excess on a row relative to equal endpoint traffic. Keep its balanced 12- or 18-mixed-triple assignment at $0<m<1$. Consider all single-arrival scores with conditional mean $F$ on **every** row. Define width as the maximum possible score minus the minimum, over all logs. Allow nonzero scores on releases. Put

$$
 \lambda=m/(1-m),\qquad \beta=2m/(9-2m),\qquad
 L=\begin{cases}1/2&\text{binary},\\1&\text{at least three valid answers}.\end{cases}
$$

| Feedback | Sharp width |
|---|---|
| Strict, binary | $\max\{1/2,5m/(6-2m),\lambda/3\}$ |
| Strict, at least three valid answers | $\max\{1,\lambda/3\}$ |
| Full completion on handoff, either alphabet | $\max\{L,mL+\beta[1-(1-m)L]\}$ |

These formulae also allow invalid votes. Width, maximum score and variance are separate criteria. For example, at $m=1/2$ the binary strict score can lie in $[-1/4,1/4]$ while the multiclass minimum width is one.

### Strict lower bounds

Use two or three valid names as appropriate. Average over independent permutations of the positions on each side, fair side exchange and all permutations of those names including truth. The resulting conditional average scores stay within any original range. This step applies even to the sparse design. Conditional on each original arm, the permuted votes have exactly the corresponding uniform-sampling law, so the average target also uses uniform sampling. A uniform release token therefore has a mean score $c$ on mixed assignments and $-\lambda c$ on endpoints by the all-agree row. With conflicting unanimous endpoints and the two tokens chosen to make their average error $L$, the mean on mixed assignments must be $c-L$. Hence width $w\ge L$ under either feedback rule.

Restrict to two valid vote values, correct and wrong. On pure handoffs with $i=1,2$ wrong votes write the mean score as $\lambda(E_i-c)$. On mixed assignments write the mean as $c$ plus an offset. The offsets $A,B$ refer respectively to a correct pair with wrong singleton and a wrong pair with correct singleton. The offsets $T,W$ refer to a split pair with correct and wrong singleton, respectively. Averaging over the two split orders is valid by role randomization.

For the numbers of wrong votes on old and new, the profiles $(0,3),(0,1),(1,1),(2,3)$ imply

$$
 A+B=-1,\quad 9E_1+6T+3A=0,\quad
 18E_1+8T+4W+2A=0,\quad 9E_2+6W+3B=0 .
$$

These follow by counting 18 equiprobable mixed panels, with endpoint terms scaled by $\lambda$. Thus

$$
 W=T+A,\qquad E_1=-(T+W)/3,\qquad E_2=(1-T-W)/3 .
$$

The endpoint gap gives $w\ge\lambda/3$. Also $T\le w+\min(A,-1-A)$, so $T+W\le2w-3/2$. Comparing the second endpoint score to a release gives $w\ge\lambda E_2\ge\lambda(5/2-2w)/3$, equivalent to $w\ge5m/(6-2m)$. For three or more valid answers this last inequality is redundant.

The same arithmetic proves the strict **one-sided** bounds even for binary votes. If all scores are at most $z$, then $T,W\le z-c$ and $z\ge\lambda(E_2-c)$ imply $(3-m)z\ge m(1-c)$. Use $c\le z$ or $c=0$ to obtain $m/3$ or $m/(3-m)$ respectively. The constructions in the harm review attain these ceilings.

### Strict attainment

The multiclass pair score from the harm review with $a=m/3,d=0$ has exactly the width shown above. In the binary problem take

$$
 c=(1-m)/2,\quad A=B=-1/2,\qquad
 T=\max\{0,\min\{1/4,5m/(6-2m)-1/2\}\},\qquad W=T-1/2 .
$$

Use the formulas for $E_i$ above. On handoff count only valid wrong votes, treating invalids like correct votes for this score. On a release or a projected unanimous triple use the release score. This projection preserves every wrong-release indicator, since binary votes have a single valid wrong token. Actual releases require no key.

One verification of unbiasedness starts with $T=0$. Before masking, average the fraction of wrong votes with the fraction of all-wrong pairs on each endpoint. On a mixed panel average the singleton error with the all-wrong majority pair indicator. The two type means agree by uniform pair and singleton margins. Zeroing these statistics on releases subtracts the respective wrong releases. Use the endpoint statistic minus $c$, scaled by $\lambda$, and $c$ minus the mixed statistic. Adding $T$ to the two split-majority offsets and subtracting $2T/3$ from each $E_i$ preserves the identity, since two of the three pairs split on a nonconstant binary endpoint. The minimum is $-m/2$. Subtracting it from the maximum gives $\max\{1/2+T,\lambda(1/2-2T/3)\}$, the claimed width.

### Completion

On the shuffled 011/011 witness with truth 0 and randomized answer names, the mixed release probability conditional on mixing is $2/9$ on every arm and all those releases are wrong. Thus the mean score on a completed handoff is $\beta(1-c)$. The common-agreement and conflict comparisons above give

$$
 w\ge \max\{c,\beta(1-c)\}+\max\{\lambda c,L-c\}.
$$

The right side is nonincreasing up to $c=(1-m)L$ and nondecreasing thereafter because $\lambda>\beta$. Set $c$ to that value. Return $c$ on a mixed release, $-\lambda c$ on a pure release and the residual $(F-r)/q$ on handoff, where $r$ is the assignment-weighted sum of the release scores on the completed row and $q$ its referral probability.

When both endpoints refer, the total mixed release mass is at most $2m/9$, giving handoff scores in $[-\beta c,\beta(1-c)]$. When just one refers write $u$ for total mixed release mass and set $d=m/2-u\ge0$. The handoff score is $(c-W)d/(1/2+d)$ with $W$ the releasing endpoint's error. Its lower bound $-(1-c)m/(1+m)$ is at least $-mL$ since $2L\ge1$. Its upper bound is $c$. On conflicting releases the score is $c$ minus their mean error. These cases attain the displayed lower bound, proving the width formula.

## Reproduction

From the repository root run

```sh
artifacts/reviewer/expansion/venv/bin/python -B -m studies.escalation_audit.reviews.final_referee
```

The checker uses rational arithmetic for both widths at 101 mixed shares on both designs, enumerating six-vote equality patterns with invalids. It also exercises the actual grouped decision, veto and price code on synthetic inputs. The additional checks I reran were `efficiency_check`, `minimax_referee`, `joint_referee`, `harm_referee`, `completion_referee`, `exposure_referee` and `veto_referee`. The cost and algebra checks do not establish human-label validity or deployment feasibility.
