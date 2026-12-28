# Fixed-batch directions from a retained half of the signs

**Independent mathematical review, 28 December 2026 UTC.** The proposed geometric test is valid for independent source assignments at one fixed horizon. The three refinements below raise or preserve every factor for the chosen direction under their stated conditions. This does not guarantee higher power if two simultaneous declarations cause abstention. [Synthetic checks](coin_referee.py) use no recorded rows.

## What the proof needs

Fix the batch, including all potential votes and correct labels. Orient the calculation toward a positive new-minus-old difference, which favors old. Reverse every sign to test the other direction. In a source with $r$ eligible rows let $P,N$ be the true counts of $+1,-1$ and $A,B$ their observed counts. Each nonzero must appear with probability exactly one half with its true sign. Every other log is zero. The [completion implementation](../completion.py) returns **twice** those raw signs from its profile check. Use the undoubled signs here.

Use the full source size unless the observation protocol identifies a smaller eligible set independently of the lottery. In particular, the unobserved reference on an automatic decision cannot rule out a change. With both endpoints computed, the one-sided opportunities are exactly the cases where one endpoint releases and the other refers. Count them all, including correct releases. A differing pair of automatic answers is a separate conflict. Set its sampled contribution to zero and let $k$ count all such pairs across the batch. Identical actions contribute zero. Use factor one for a source with no eligible rows.

For each fixed $\lambda>0$ put $v=\lambda r$ and
$$
c=\min(1,2e^{-v}),\qquad f(0)=c,\qquad f(\pm1)=2e^{\pm v}-c .
$$
All three values are nonnegative. The expected row factor is $e^{v d}$ for a true nonzero $d$, and $c\le1$ for a tie. Hölder's inequality therefore gives
$$
E\left[\prod_{i=1}^r f(Z_i)^{1/r}\right]\le e^{\lambda(P-N)}
$$
under arbitrary dependence in the source. For independent sources multiply their factors and then multiply by $e^{-\lambda k}$. The expectation is bounded by the exponential of $\lambda$ times the full batch total, since each hidden conflict contributes at least $-1$. Use the same $\lambda$ across sources within a product. Mixing the products with prespecified weights preserves expectation at most one under a nonpositive total. Markov's inequality at 40 gives at most 2.5% for that false direction. At zero a union bound gives 5% for either direction. A nonzero total has only one wrong direction. These are unconditional error probabilities over the lotteries.

## Three refinements

Write
$$
u(a)=c^{1-a/r} f(+1)^{a/r},\qquad
w(b)=c^{1-b/r} f(-1)^{b/r},\qquad u(0)=w(0)=c .
$$
When $f(-1)=0$, take $w(b)=0$ for $b>0$. The geometric factor is $u(A)w(B)/c$.

**Arbitrary within-source dependence.** Use $u(A)+w(B)-c$. The gain is $(u(A)-c)(c-w(B))/c\ge0$. Both sequences are convex, including the zero boundary. The chord on $[0,P]$ bounds $u(A)$ above, so $E u(A)\le[c+u(P)]/2$ by $EA=P/2$. The analogous inequality holds for $w(B)$. This yields the sharp expectation bound for either factor under these marginal assumptions,
$$
\frac{u(P)+w(N)}{2}\le e^{\lambda(P-N)} .
$$
Indeed, a fair coin revealing all positives alone or all negatives alone attains the left side for both factors. This is a legal coupling for the geometric proof. No such joint revelation is required in the actual design.

**Whole-source paired sampling.** A fair coin observes the full eligible source total $S=P-N$ or skips it. Use $2e^{\lambda S}-c$ if sampled, even at $S=0$, and $c$ if skipped. Nonnegativity follows from $S\ge-r$, and the expectation is exactly $e^{\lambda S}$. The preceding bound shows that this sampled factor dominates $u(P)+w(N)-c$. Carry the sampling indicator. Removing sources with no true changes can alter the statistic whenever $c<1$.

**One source-wide endpoint coin.** Suppose one arm reveals the entire positive count $P$ and the other reveals the entire negative count $N$. With a common voter the old arm reveals $P$ because only a referral by old can expose an error made exclusively by new. With both panels computed and only the live handoff labelled the same argument holds after separating conflicts. For the reversed direction exchange the arms and the positive and negative opportunity caps.

Let $\mathcal C$ contain feasible count pairs. Use all nonnegative integer pairs $p+n\le r$ for the common voter. With both panels computed also impose $p\le r_+$ and $n\le r_-$ for the counts of new-only and old-only releases, respectively. Starting from $w$, compute
$$
\phi(p)=\min_{n:(p,n)\in\mathcal C}\{2e^{\lambda(p-n)}-w(n)\},
\qquad
\psi(n)=\min_{p:(p,n)\in\mathcal C}\{2e^{\lambda(p-n)}-\phi(p)\}.
$$
Use $\phi(P)$ on the positive-revealing arm and $\psi(N)$ on the negative-revealing arm, even if the observed count is zero. The preceding expectation bound gives $\phi\ge u$. The first minimum then guarantees $\psi\ge w$. For every feasible pair,
$$
\tfrac12[\phi(p)+\psi(n)]\le e^{\lambda(p-n)} .
$$
Every coordinate touches at least one equality. A minimizer in the first step must still give equality after the second, since $\psi\ge w$. A minimizer in the second gives equality directly. Thus no one coordinate can be raised while keeping the others fixed under these pointwise constraints. Other tradeoffs and stronger tests for a particular population remain possible.

The two direct rules use stronger observation assumptions. In the [four-arm example](early_recount.md) with one true sign of each kind, every draw reveals exactly one sign. Feeding that partial sum into the paired sampled factor at $\lambda=\log 2$ gives expected factor **2** at zero instead of at most one.

## Falsification checks

On the fixed grid $.02,.04,.08,.16,.32$ with equal weights and cutoff 40, the geometric rule gives the following exact counts.

* In the [clustered null](validation.md) none of 256 assignments of the informative sources declares a direction. The other sources all have factor one.
* Take six sources of 16 identical signs each, three positive and three negative. The only false declarations are the two draws selecting all sources of one sign and none of the other. Independent fair coins give $2/64=3.125\%$. A uniform quota of three gives **$2/20=10\%$** despite identical row marginals.
* Take 20 singleton sole positive errors and 20 singleton conflicts hiding negative errors. The total is zero. Omitting the conflict penalty gives a false positive whenever at least 10 sole errors are observed, **58.8099%** of draws. Including it gives zero declarations here.

The checker also solved 1,162 linear programs for sizes one through six, every feasible true count pair, the grid and two boundary probes $v=\log 2,\log 3$. The variables are probabilities on $(A,B)$ with prescribed half-means. Every feasible count law can be realized by drawing subsets uniformly within each sign conditional on the counts. Both worst expectations matched the displayed bound. All 2,044 endpoint constraints passed, including a tight constraint for every coordinate. These numerical checks supplement the proofs.

For independent singleton observations a simpler exact alternative is to condition on $m$ retained nonzeros. Given $T$ true nonzeros and $P$ positives the observed positive count is hypergeometric with $m$ draws. Maximize its upper tail over $m\le T\le r_{\rm total}$ at $P=\min(T,\lfloor(T+k)/2\rfloor)$ for a conservative null test. A shared lottery usually destroys uniform subset sampling. Neither approach supplies an anytime guarantee, a population forecast, or permission to select a test after seeing which one declares.

Run the checker from the root with Python 3.12 and SciPy using

~~~sh
artifacts/reviewer/expansion/venv/bin/python -B studies/escalation_audit/reviews/coin_referee.py
~~~
