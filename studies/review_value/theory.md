# When is a unanimous answer worth reviewing?

A review can find a mistake, repeat it, overturn a correct decision or fail to issue a verdict. A policy that sends more mistakes to the panel can therefore return **fewer correct answers**. The operational question is how many additional correct decisions a fixed number of reviews buys on the full workload.

This note derives the target and gives checks on its interpretation. All numerical examples are constructed. The [development plan](development.md) specifies the estimators. The identities and sensitivity calculations below add no tests to the confirmatory decision.

## 1. One decision per input

Fix a writer and a corpus. Use the **first three** draft slots. A valid triple has three binary verdicts, with majority $W$. Otherwise both policies defer, even if the available votes agree. Let $N$ count all inputs, $n$ count valid ones and $v=n/N$. Below, averages and probabilities are over **valid** cases unless stated otherwise. For $n=0$ there is no ranking, all policies defer and their gain is zero. Rates with zero denominators are undefined.

The router sees pre-review information $X$ from the permitted task and three drafts. The corpus and writer delimit quotas. Additional draws, reader votes, realized review costs and the reference $Y$ are unavailable for routing. When a policy buys review, three fixed readers each get one of the three drafts by a uniform random permutation. A missing required vote defers that assignment, even when two votes suffice mathematically. The other assignments keep their original probabilities. Assume that implementing an assignment reproduces its isolated responses and that decisions on other cases do not affect these responses.

For each valid input let $E=1\{W\ne Y\}$ indicate majority error. Over the six assignments let $F$ be the fraction issuing the opposite of $W$ and $D$ the fraction deferring. A fraction $1-F-D$ keep $W$. The paired outcome table is exact for binary answers.

| Writer | Review correct | Review wrong | Review deferred |
|---|---:|---:|---:|
| Wrong | $C=EF$ | $E(1-F-D)$ | $B=ED$ |
| Correct | $(1-E)(1-F-D)$ | $H=(1-E)F$ | $L=(1-E)D$ |

Review corrects mass $C$, spoils $H$, loses correct decisions $L$ to deferral and turns errors $B$ into deferrals. Subtract the writer outcome in each column. The changes in correct, wrong and deferred mass are

$$
\Delta=C-H-L=(2F+D)E-F-D,\qquad
\Delta_W=H-C-B,\qquad
\Delta_D=B+L.
$$

They sum to zero. A wrong answer becoming a deferral improves the wrong-answer rate without adding a correct decision. Accuracy conditional on issuance is correct mass divided by coverage and can move differently again. The panel's failure mass $P$ is its wrong plus deferred mass, so $\Delta=E-P$.

**What to predict.** Write $r(x)=\Pr(E=1\mid X=x)$ for writer risk, $c(x)=\mathbb E[F\mid E=1,x]$ for conditional repair probability and $b(x)=\mathbb E[F+D\mid E=0,x]$ for conditional loss of a correct decision. Then

$$
\underbrace{r(x)c(x)}_{\text{expected corrections}}
-\underbrace{(1-r(x))b(x)}_{\text{expected spoils and losses}}
= g(x) = \mathbb E[\Delta\mid x] = r(x)-\mathbb E[P\mid x].
$$

An empty group's rate is undefined. For the formulas only, set its coefficient to zero. Risk sets the maximum correction opportunity. The expected corrections are the part this panel can realize. Signed gain subtracts the lost successes. In particular $r-1\le g\le rc\le r$. If $c+b>0$, buying review beats stopping exactly when $r>b/(c+b)$ on this endpoint. If $c=b=0$ it breaks even.

Let $a_i\in[0,1]$ be an input's inclusion probability, independent of the assignment and unseen outcomes given the routing information. Extend $a_i$ by zero to invalid triples. The finite expected yield per original input, averaging only policy randomization, is

$$
V(a)=\frac{1}{N}\sum_{i\ {\rm valid}}\left(1-E_i+a_i\Delta_i\right).
$$

The gain over stopping is $v\,\overline{a\Delta}$. For a review rate $q=\bar a>0$ the gain per review is $\overline{a\Delta}/q$. Two equal-rate policies differ by $v\,\overline{(a-a')\Delta}$. Relative to uniform random review this is $v\,\mathrm{Cov}(a,\Delta)$ with divisor $n$. Both routers can lose to stopping even when this covariance is positive.

For the primary transfer comparison take the **value-minus-risk** difference in $V$ separately for OLMo on SEM-TAB-FACTS, SciTail and RuleTaker, then average the three differences equally. The quota is 10% of valid triples **inside each corpus**. Pooling all cases first changes the weights. Neither the six assignments nor the 20 starting triples used in the [companion experiment](../review_or_resample/reference/RUNBOOK.md) are extra observations for this comparison.

## 2. The best use of a review budget

Consider the information available when ranking a finite batch. Let $g_i$ denote expected gain conditional on **that information**. It reduces to $g(X_i)$ when other cases convey no additional information about case $i$ given $X_i$. This distinction allows dependence within a batch. Linearity alone gives the conditional objective $\sum_i a_i g_i$ up to the common baseline and denominator. Ranking the observed $\Delta_i$ after scoring would instead use hindsight.

**Exact quota.** For $0<q<1$, choose a threshold $t$ with at most $nq$ scores strictly above and at least $nq$ at or above. Include all scores above $t$, none below, and give each member of the cutoff tie probability

$$
\frac{nq-\#\{i:g_i>t\}}{\#\{i:g_i=t\}}.
$$

Choose $t$ among observed scores. Endpoints select none or all. The same rule applies to any frozen ranking score. At 13 valid inputs, one clear leader and a three-way tie for second, 10% means selecting the leader and giving each tied case probability 0.1. This is an exact expectation. A batch implementation can randomly round the remaining count between its neighboring integers, preserving its mean, then sample uniformly within the tie. Under resampling, count every copy in the cutoff and the denominator. Keep paired policies on the same source draws.

**Positive unequal costs.** With one expected resource budget $\sum_i a_i k_i=K$, where $k_i>0$ is the conditional expected additional cost and $0\le K\le\sum_i k_i$, rank by $g_i/k_i$. In the tie formula use these ratios as scores, replace $nq$ by $K$ and both counts by sums of costs. Use a common inclusion probability across tied ratios.

**Proof and regret.** Let $a^*$ be this allocation and $t$ its ratio threshold. For any other allocation $a$ spending the same expected budget,

$$
\sum_i (a_i^*-a_i)g_i
=\sum_i (a_i^*-a_i)(g_i-tk_i)
=\sum_i |a_i^*-a_i|\,|g_i-tk_i|\ \ge 0.
$$

The first equality cancels cost. The second follows because a case above threshold is fully selected, a case below is excluded and a tie has zero margin. Unit costs give the quota result. Under an **upper bound** on spend, stop once all positive gains have been taken. Any negative gain can be dropped to improve yield. The registered exact quota can force such reviews. Unequal-cost randomization controls expected cost. A hard cap on realized expenditure, several resource constraints or shared batching costs may require different optimization.

For unit cost let $\hat a$ rank fitted scores $\hat g$ at the same quota. Since $\hat a$ maximizes fitted gain, $\overline{(a^*-\hat a)\hat g}\le0$. Thus regret per valid input obeys

$$
0\le \overline{(a^*-\hat a)g}
\le \overline{|a^*-\hat a|\,|g-\hat g|}
\le \sqrt{2\min(q,1-q)\,\overline{(g-\hat g)^2}}.
$$

The last step uses Cauchy–Schwarz, $|a^*-\hat a|\le1$ and $\overline{|a^*-\hat a|}\le 2\min(q,1-q)$ by counting selected or unselected mass. Squared loss targets the conditional mean because conditional squared error equals conditional variance plus squared bias for a fixed predictor. A smaller average prediction loss need not give a better ordering near the cutoff. The bound uses target-population errors and offers no guarantee after changing writer and domain.

**Cost and deferral preferences.** If a correct answer earns 1, a wrong answer earns $-w$, and deferral earns $-d$, the change before compute cost is

$$
(1+w)(C-H)-(1+d)L+(w-d)B.
$$

This follows by taking $\Delta-w\Delta_W-d\Delta_D$. Use its conditional expectation for the alternative utility. With resource price $\lambda$ subtract $\lambda k_i$ per review. The study's correct-output endpoint uses $w=d=0$ and reports work separately. At fixed quota, nominal calls can match while tokens, retries, price and latency differ. Include writer and routing overhead when comparing whole systems. Research-only calls used to enumerate assignments are outside deployment cost.

## 3. When can an error score suffice?

With unit costs at a given quota, risk ranking is optimal exactly when no case receiving positive probability has lower $g$ than one with spare capacity. Otherwise transfer a small equal amount of selection probability between the two. Conversely, if no such pair exists, all selected mass satisfies the threshold rule above, with arbitrary allocation on a gain tie.

On a finite batch, risk ranking with uniform ties is optimal at **every** exact quota if and only if $g$ is a nondecreasing function of $r$ on that batch. For a strict inversion, choose a quota that includes everyone at or above the higher risk level. Exchanging the pair improves the objective. If risks tie but gains differ, put the cutoff inside the tie and transfer mass to the better case. These two arguments prove necessity. Sufficiency follows from the threshold rule. A perfect panel is unnecessary. For example, constant repair and loss probabilities give $g=(c+b)r-b$. Variable probabilities may also preserve the order.

**Counterexample with unanimous triples only.** Suppose the router can distinguish two equally common types and knows their exact conditional frequencies. Everyone issues a valid initial triple. Each row is per 100 cases of its type.

| Type | Majority errors | Corrections | Spoils | Correct lost to deferral | Net |
|---|---:|---:|---:|---:|---:|
| A | 40 | 16 | 14 | 4 | −2 |
| B | 20 | 12 | 1 | 1 | +10 |

The remaining decisions can stay unchanged. Every outcome can be realized by a grid constant across columns. With a 10% quota, risk and gross corrections both select a fifth of type A, losing 0.2 percentage points over stopping. Ranking net gain selects a fifth of type B, gaining 1.0 point. Random review gains 0.4 points. This example concerns the action taken after agreement. Every input has the same vote margin.

### What accounts for a difference between fitted policies?

For $h=a_{\rm value}-a_{\rm risk}$, $\bar h=0$. Three equivalent accounts of the difference per valid input answer different questions.

1. **Transitions.** $\overline{h\Delta}=\overline{hC}-\overline{hH}-\overline{hL}$. Did additional rescues pay for spoils and lost coverage?
2. **Errors captured.** $\overline{h\Delta}=\overline{hE}-\overline{hP}$. If the value policy selects fewer writer mistakes and still wins, it must select even fewer panel failures in the same units. A true risk oracle maximizes expected error capture. A fitted risk score can miss that oracle.
3. **Within writer outcomes.** Let $\alpha$ be mean $F$ among errors and $\beta$ mean $F+D$ among correct writers. Define $u=E(F-\alpha)-(1-E)(F+D-\beta)$. Substitute into the transition identity to obtain
   $$
   \overline{h\Delta}=(\alpha+\beta)\overline{hE}+\overline{hu}.
   $$
   The first term holds conditional repair and loss rates fixed. The second term records departures within errors and within successes. Set an absent group's coefficient to zero. With only one group the first term vanishes. This is descriptive accounting. Sparse transitions, transfer error and scoring noise can all affect it.

The quantity $M=\sum_i (h_i)_+=\sum_i(-h_i)_+$ measures how many expected selections move. For $M>0$ the full-input advantage equals $M/N$ times the difference in mean $\Delta$ on the positive and negative sides weighted by $|h|$. Thus $2M/N$ bounds its absolute size, with equality possible when gains on the two sides are $+1$ and $-1$. A common uniform draw per input realizes the maximal overlap $\sum_i\min(a_i,a'_i)$. Independent draws give overlap $\sum_i a_i a'_i$. The expected contrast is identical under either coupling.

**Checks on training targets.** At fixed design, penalty and intercept convention, ridge predictions are linear in the target vector. Since $\Delta=E-P$, the raw gain fit equals the raw risk fit minus the raw panel failure fit. Separate penalty selection or clipping can break this identity. A weighted logistic head with positive weight $w>0$ targets $wp/(wp+1-p)$ for event probability $p$, by minimizing weighted log loss. Subtracting $\log w$ from its logit undoes this population tilt. Regularization and misspecification can still affect calibration. Two differently tilted heads need not preserve the ordering of their probability difference.

If $Z$ is the change in correctness under one randomly drawn assignment, its mean for a fixed writer, grid and label is $\Delta$. Its nonzero values all have the same sign because the writer outcome is fixed. Consequently $\mathbb E[Z^2\mid W,\text{grid},Y]=|\Delta|$ and the expected assignment-level squared loss for score $s$ is $(s-\Delta)^2+|\Delta|-\Delta^2$. Enumerating the six assignments removes this source of noise from the mean target. It does not multiply the number of independent cases.

## 4. What a unanimous stratum can establish

**Correcting consensus.** In a set of unanimous cases, sum over the set with any fixed nonnegative routing weights $a_i$. Write $T=\sum_i a_i F_i$ for expected issued flips and $J=\sum_i a_i L_i$ for lost correct decisions. When $T>0$ the policy improves on stopping in that set exactly when

$$
\frac{\sum_i a_i E_i F_i}{T} > \frac12 + \frac{J}{2T}.
$$

Indeed the gain in counts is twice the corrected flip mass minus $T+J$. If $T=0$ the gain is $-J$. Merely finding many unanimous errors gives no positive lower bound. A stratum can contain most errors simply because it contains most inputs. Distinguish its share of all errors $\Pr(U\mid E=1)$ from its own error rate $\Pr(E=1\mid U)$.

**Which cases get the calls?** Let $S$ denote a split and $U$ unanimity. Let $p_j$ be the valid-case fraction in stratum $j$, $\mu_j$ its mean gain and $a_j$ the policy's mean review probability there. A split-first ranking at quota $q$ assigns total valid-case mass $\min(p_S,q)$ to splits and the balance to unanimous cases, uniformly within each group. Denote this ranking by $a^0$. The policy of reviewing exactly every split has rate $p_S$ and can have a different budget.

Put $m=\min(p_S,q)-p_S a_S\ge0$. This is review mass moved from splits to unanimous cases. Center $a$ and $\Delta$ within each stratum and use the common quota to obtain

$$
\frac{V(a)-V(a^0)}{v}
=\sum_{j\in\{S,U\}}p_j\,\mathrm{Cov}_j(a,\Delta)
+m(\mu_U-\mu_S).
$$

The covariances measure targeting relative to random selection **at the policy's actual rate within each stratum**. The last term prices the change in volume between strata. If either group is absent, omit the absent term and the transfer term. If unanimous cases have smaller mean gain, the within-group improvements must overcome the displacement cost. A separate 10% ranking restricted to unanimous cases tests a different allocation. Positive overall performance alone cannot establish successful targeting inside consensus.

**When can the panel flip?** On unanimous triples a flip requires two votes contradicting the common verdict, in distinct rows and columns of the reader-by-draft grid, with the remaining row's vote in the remaining column available. This is also sufficient because the two entries uniquely complete a permutation. Contradictions confined to one reader or to one draft cannot flip the decision. Identical drafts can still allow a flip if two readers consistently disagree with the writer. A selector restricted to the initial verdicts has no such opportunity on unanimity.

On complete grids the following are all attainable flip counts. Count contradictions against the writer majority, regardless of the reference.

| Contradictory entries among nine | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Flips among six assignments | 0 | 0 | 0–1 | 0–2 | 2–4 | 2–4 | 4–6 | 5–6 | 6 | 6 |

The [exhaustive check](tests/test_theory.py) visits all $3^9$ grids with entries keep, reverse or missing, including all $2^9$ complete ones. Each missing cell occurs in two assignments. Exactly one deferral is impossible. Every other count from zero to six is attained, and for each attainable deferral count all flip counts from zero through the number of issued assignments are attained. These are combinatorial restrictions on possible grids. They make no independence assumption about the readers.

### How far can marginal rates take us?

Suppose all we know in a stratum is writer risk $r$, mean flip rate $f$ and mean deferral rate $d$. Over arbitrary mixtures of cases compatible with these three rates, the sharp limits on mean gain are

$$
\max(0,r+f-1)-\min(1-r,f+d)
\quad\le\quad \mathbb E[\Delta]\quad\le\quad
\min(r,f)-\max(0,f+d-r).
$$

To maximize gain, place the errors first on flips, then on deferrals, then on unchanged verdicts. This maximizes corrections and minimizes losses on correct cases simultaneously. Reverse the order for the minimum. Both limits can be attained by mixing cases whose six assignments agree on the outcome. For example, 20% writer error, 10% flips and 5% deferrals permit anything from a 15-point loss to a 10-point gain. Knowing the full grid for each case can narrow these limits.

**Sharp bounds given the grids and an error count.** Fix one writer, one triple per input and a set with exactly $K$ writer mistakes. Hold the grids and any signed, reference-independent weights $h_i$ fixed. For example use $(a_i-a'_i)/N$ to isolate the set's contribution to a policy difference. Put $s_i=h_i(2F_i+D_i)$ and $A=-\sum_i h_i(F_i+D_i)$. With $s_{(1)}\le\cdots\le s_{(n)}$ sorted over the set of $n$ cases,

$$
 A+\sum_{j=1}^{K}s_{(j)}
 \quad\le\quad\sum_i h_i\Delta_i\quad\le\quad
 A+\sum_{j=n-K+1}^{n}s_{(j)} .
$$

The middle expression equals $A+\sum_i E_i s_i$. Place the $K$ errors on the smallest or largest coefficients to attain the limits when each case can take either binary reference independently. Empty sums are zero. This respects a **single shared reference across all six assignments**. It does not jointly optimize over writers, replicated copies or overlapping triples with linked references. The limits describe uncertainty about where errors occur given their count. Filling missing reader verdicts with the references fixed is a different sensitivity analysis.

## 5. Scope and precedents

The allocation principle is established. [Luedtke and van der Laan](https://pmc.ncbi.nlm.nih.gov/articles/PMC6052884/) study randomized treatment allocation with limited resources. [Qiu, Carone and Luedtke](https://arxiv.org/pdf/2201.06669) allow stochastic costs. [Okati, De and Gomez-Rodriguez](https://arxiv.org/pdf/2103.08902) threshold conditional loss differences for triage. [Jitkrittum et al.](https://papers.nips.cc/paper_files/paper/2023/file/1f09e1ee5035a4c3fe38a5681cae5815-Paper-Conference.pdf#page=5) analyze when confidence suffices for a cascade.

The direct LLM precedents are close. [Wang et al., Proposition 1 and §5](https://arxiv.org/pdf/2609.07786#page=3) rank signed rescue minus harm at fixed capacity and compare with error prediction. [Xu](https://arxiv.org/pdf/2612.11599) distinguishes error prevalence, conditional repair and damage for tool selection. [Noorani et al.](https://arxiv.org/pdf/2610.22245) jointly consider further weak-model inference and stronger assistance. These preprints already motivate testing incremental value against risk.

The prospective question here is whether that distinction transfers jointly across writer and task for **a fallible, randomly assigned panel reviewing three drafts**, including cases with no dissent. The transition, displacement and grid checks separate several ways a policy can appear to succeed. They cannot establish why a reader changed its mind, certify the released references, or establish a general advantage for learning gain. [Exact arithmetic examples](theory.py) and [tests](tests/test_theory.py) run on invented cases only.
