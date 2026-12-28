# Independent check of the three-vote minimax claim

28 December 2026 UTC. This is an analytic review using constructed finite laws. No task outcomes are used. [The verification script](minimax_referee.py) runs with Python 3.12 and the standard library.

**Verdict.** The worst-case asymptotic variance coefficient is **16/9 per independent arrival**, in units of a probability contrast. Eight equally likely triples attain it. The proposed 20-arm design also attains it. A related exact finite-sample decision bound needs a separate argument. For the resolution target in [the plan](../plan.md), the sharp randomized requirement is 139,534 arrivals. A conventional nonrandomized equal-tail binomial rule first passes at 139,670. Both conclusions assume the unrestricted model below. They give no guarantee about a budget for exposure, labels or calls.

## Model and upper bound

Write the old roles as \(A_0,A_1,A_2\), the new roles as \(B_0,B_1,B_2\). Each independent arrival has a stable six-vote vector and one truth. The joint law is otherwise arbitrary. A panel releases only when all its votes are the same valid answer. The observation contains its roles and votes, plus the truth exactly on handoff. There is no other observation informative about the latent state. Write \(d\) for new minus old wrong-release indicators on that state and \(\Delta=E d\).

For votes \(x,y\), let \(F(x,y)\) indicate the same valid wrong answer, and \(G(x,y)\) indicate that at least one vote fails to give the valid correct answer. Invalid votes count as failures in \(G\). In a mixed triple \(x,y,z\) with \(x,y\) of the same group, define the two versions

\[
 W_{\rm avg}=\{G(x,z)+G(y,z)\}/2-F(x,y),\qquad W_{\rm one}=G(x,z)-F(x,y).
\]

Both vanish on release, so their evaluation then needs no truth. Whenever \(F=1\), both cross terms equal one. Thus \(0\le W_{\rm avg}\le 1\) and \(W_{\rm one}\) is binary. On an endpoint triple let \(W=H\sum_{\rm pairs}F\), with \(H\) indicating handoff. This too is binary, since two matching valid wrong pairs imply release. For every arm take \(\sigma=+1\) for an old majority and \(-1\) for a new majority. Record \(C=\sigma(2W-1)\).

Choose one of the following eight triples uniformly and independently on each arrival. Indices are modulo three.

| Panel | Definition of \(W\) | Number |
|---|---|---|
| \(AAA, BBB\) | Endpoint expression above | 2 |
| \(A_i,A_{i+1},B_i\) | \(G(A_i,B_i)-F(A_i,A_{i+1})\) | 3 |
| \(A_i,B_i,B_{i+1}\) | \(G(A_i,B_i)-F(B_i,B_{i+1})\) | 3 |

The cross terms cancel in the signed sum. For group \(X\), \((1-H_X)\sum F_X\) equals three times its wrong-release indicator. Consequently \(\sum_{\rm arms} C=6d\) pointwise. This gives the exact identities

\[
 E[C\mid\text{state}]=3d/4,\qquad
 K=\#\{C=1\}\sim{\rm Binomial}(n,1/2+3\Delta/8),\qquad
 n\,{\rm Var}(4\bar C/3)=16/9-\Delta^2.
\]

The 20-arm allocation uses each endpoint with probability \(1/8\) and each mixed triple with probability \(1/24\). Each within-group pair has total mixed weight \(1/8\), and each cross edge has the same total coefficient on both sides under \(W_{\rm avg}\). This preserves the expectation and gives \(n\,{\rm Var}(4\bar C/3)\le 16/9-\Delta^2\). To obtain the exact binomial experiment with 20 arms, replace the average by the cross term at the first member of the cyclic pair \((i,i+1)\) on both sides. Each cross edge then occurs once per side. Equivalently round a zero score to an independent fair sign. The averaged score itself need not be binary.

## A scalar least-favorable family

Start with truth 0 and the displayed law. Independently permute the positions inside each group, permute the three answer names including the truth, and swap groups with probability one half. On a swap negate \(S\).

| A | B | Mass before symmetrizing | \(S\) before swap |
|---|---|---:|---:|
| 000 | 111 | 1/3 | 1 |
| 111 | 112 | 1/9 | −3 |
| 111 | 122 | 2/9 | −3 |
| 112 | 112 | 1/3 | 0 |

Use \(P_\theta=(1+\theta S)P_0\) for \(|\theta|<1/3\). The mean score vanishes and \(\Delta(\theta)=4\theta/3\). The truth marginal stays uniform while the relation between truth and votes changes. The family requires only three valid answers and no invalids.

For each observed cell \(o\), let \(m=P_0(o)\) and \(q=E_0[S\,1\{o\}]\). The table groups cells into symmetry orbits. Within each row the mass and signed mass split in the same proportions across individual vote names, positions and visible truths, by permutation invariance. A release row combines all compatible hidden truths.

| Panel | Observable cell type | \(m\) | \(q\) |
|---|---|---:|---:|
| AAA | release | 1/2 | −1/2 |
| AAA | handoff | 1/2 | 1/2 |
| AAB | AA correct, B wrong | 1/6 | 1/6 |
| AAB | AA same wrong, B correct | 1/6 | −1/6 |
| AAB | AA two different wrong answers, B wrong | 1/3 | 1/3 |
| AAB | AA same wrong, B different wrong | 1/6 | −1/6 |
| AAB | release | 1/6 | −1/6 |

For example the AAB release probability conditional on each of the four starting rows after swaps is \(0,1/2,1/6,2/9\). Its signed mass is \(-1/18-1/9=-1/6\). Swapping endpoints negates all signed masses. Thus on every triple the likelihood is \(m(1+\theta s)\), where \(s=q/m=C=\pm1\) for either score construction. Every shorter observation is a coarsening of a triple. If the smaller panel hands off, every superset also hands off. Consequently \(|s|\le1\) in every shorter cell. At zero the information is 0 for a singleton, \(1/2\) for a same-group pair, \(1/3\) for a cross pair, and 1 for every triple.

### Exact comparison of experiments

For a fixed panel, draw \(Z\in\{-1,1\}\) with mean \(\theta\), then use the kernel

\[
 {\cal K}(o\mid Z)=m(o)\{1+Zs(o)\}.
\]

This is nonnegative and sums to one since \(\sum q=0\). It reproduces the entire observation law. Conversely a triple reveals \(s\) with exactly the law of \(Z\). Thus on this family every always-triple design is equivalent to one such coin per arrival. A design allowing shorter subsets is dominated by the coins and need not be equivalent.

This comparison survives preassignment with fixed counts, correlated random allocations independent of states, and choices based on earlier completed arrivals. Condition on the previous history and simulate the next decision using its specified randomization. It even survives sequential within-arrival choices among at most three distinct roles. For any terminal path the likelihood is the likelihood of the final subset observation times the parameter-independent probabilities of the policy moves on that path. Earlier votes can be read from the final transcript. Any earlier allowed truth is available in the final subset too. Hence every path still has \(|s|\le1\), with equality for a path reaching three votes. One may also condition on all independent policy randomness first. Intermediate disclosure on a *release*, an informative new side channel, unstable responses or a fourth role would require a different argument.

For interleaved queries across a fixed set of independent arrivals, assign a separate parameter \(\theta_i\) to each arrival. Each terminal transcript has mass equal to its policy factor times \(\prod_i m_i(1+\theta_i s_i)\). Summing over transcripts gives a polynomial equal to one throughout an open box. The same identity holds at every corner \(\theta_i=\pm1\), where all factors are nonnegative. The corner distributions thus supply the joint kernel from independent coins even in this setting. If all arrivals reach three votes, the transcript recovers each coin by its score.

### Variance bound and support

An estimator based on the original observations can be simulated from these coins. At zero their information about \(\theta\) is one per arrival, while \(\Delta'=4/3\). The regular one-dimensional information bound therefore gives coefficient at least \(16/9\). To avoid any regularity assumption at structural zeros, use \((1-\varepsilon)P_\theta+\varepsilon Q\), with \(Q\) fixed, endpoint-symmetric and of full support on a finite truth and vote alphabet including invalidity. Independently replacing a simulated observation by a draw from \(Q\) with probability \(\varepsilon\) is another parameter-independent kernel. The derivative is now \((1-\varepsilon)4/3\), giving lower bound \((1-\varepsilon)^2 16/9\). Take the supremum over positive \(\varepsilon\) approaching zero. A finite submodel suffices whenever this class of laws is admitted.

This is a local regular-estimation statement. Consistency alone does not impose the pointwise variance bound. The finite decision argument below includes irregular and biased rules.

## Finite decision gate

For any \(0<\delta<4/9\), the hard family contains \(0,\pm\delta\). Under those three contrasts all possible rules can be simulated by randomized rules on \(n\) coins. The count \(K\) is sufficient. Conversely the eight-arm construction gives exactly this count experiment for *every* law at the indicated contrasts. Thus a sharp finite answer is possible for losses depending on the contrast and decision alone.

Reflect any rule by \(K\mapsto n-K\) and exchanging the directions, then mix equally with its reflection. This cannot decrease minimum correct-direction power or worsen the symmetric constraints. Each direction now has null size at most \(1/40\). The Neyman–Pearson bound for declaring positive against \(+\delta\) is the upper tail of \(K\), with probability \(\rho\) of declaring positive at \(K=k\), where

\[
 P_{1/2}(K>k)+\rho\,P_{1/2}(K=k)=1/40.
\]

Use its reflection for declaring negative. The tails are disjoint at the reported sizes. Positive means the new policy has higher error, so choose old. The wrong-direction probability is at most \(1/40\) by monotonicity. A randomized 95% interval yielding these choices inverts

\[
 1/40\ \le\ P_p(K<k_{\rm obs})+U P_p(K=k_{\rm obs})\ \le\ 39/40,
 \qquad p=1/2+3\Delta/8,
\]

using a single independent uniform \(U\). The middle expression is uniform at the true parameter. Clip interval endpoints to the feasible range if necessary, using the nearest feasible endpoint if the inverted range lies wholly outside. This preserves the sign decision and gives at least nominal coverage.

| Absolute change per 1,000 | First randomized \(n\) | \(k\) | \(\rho\) | Power at \(n-1\) | Power at \(n\) |
|---:|---:|---:|---:|---:|---:|
| 5 | 558,141 | 279,803 | 0.866880285134 | 0.799999564655 | 0.800000596460 |
| 10 | 139,534 | 70,133 | 0.434407348847 | 0.799999979120 | 0.800000692183 |
| 20 | 34,883 | 17,625 | 0.969786055511 | 0.799999578423 | 0.800020714252 |

The optimum randomized power is monotone in sample size because one can ignore an observation. At 10 per 1,000, the wrong-direction probability is about \(9.60\times10^{-7}\) at the sharp sample size. Dropping the boundary randomization there yields power 0.799349718876. The first conventional nonrandomized equal-tail crossing uses **139,670** arrivals, declares positive at \(K>70{,}201\) and negative at \(K<69{,}469\), and has power 0.800000036191. This last minimality concerns that particular count rule. Extra ancillary randomness in the full transcript may implement other rules.

The script bounds both tail and atom probabilities by rational intervals. It scales the modal weight to \(10^{40}\), recursively floors outward, and uses the fact that each recurrence multiplier is at most one. Even after truncation each weight has error at most \(n\), so the sum has error at most \(n(n+1)\). The reported crossings are certified by interval comparisons, including every intermediate sample size for the nonrandomized rule.

The finite gate presumes a fixed number of independent arrivals, independent panel draws for the attaining construction, and correct handoff labels. Exact allocation quotas, repeated variants of a source, a finite population sampled without replacement and optional stopping require separate calibration. The lower bound by the coin comparison continues to hold for fixed-count assignment on independent arrivals.

## Why eight arms are necessary for a fixed optimal allocation

This structural result assumes a fixed design with panel probabilities \(\pi_j\) independent of the latent state and a regular estimator at every full-support law. Restrict to the finite alphabet of the hard family plus an invalid symbol. Normalize the target to \(a(z)=3d(z)/4\) so the proposed worst variance coefficient is one. Let \(O_j(z)\) be the observation under arm \(j\). Consider all real functions \(h_j\) on those observations satisfying

\[
 \sum_j\pi_j h_j(O_j(z))=a(z)\quad\text{for every state }z.
\]

At an interior law \(L\) the finite-model information bound is the minimum over these functions of

\[
 B(L,h)=E_L\sum_j\pi_j h_j(O_j)^2-(E_L a)^2.
\]

Indeed, a centered influence function must pair with each observable score \(E[b(z)\mid j,O_j]\) to give \(E_L[a b]\) for every mean-zero latent score \(b\). Adding back \(E_L a\) gives precisely the displayed constraint. Conversely its minimum-norm centered solution is the projection onto the observed score space, yielding the bound. If there is no solution the contrast is unidentifiable. This use of the information bound does not require the investigator's estimator itself to be linear.

If an estimator attains the stated worst variance, \(\inf_h B(L,h)\le1\) for every interior \(L\). This extends to faces by mixing with an interior law and using concavity and nonnegativity of the infimum. The finite-dimensional convex minimax theorem interchanges supremum over the compact law simplex and infimum over the affine set of functions. The objective is continuous, concave in \(L\) and convex in \(h\). A minimizer exists because any one full-support law controls the squared norm on all reachable cells of positive-weight arms. Hence **one common \(h\)** satisfies \(B(L,h)\le1\) for every law.

At \(P_0\), differentiating along the hard family gives \(E_0[h s]=1\). Both second moments are at most one, so equality forces triples only and \(h=s\) everywhere on their hard-law support. Also

\[
 \sum_j\pi_j h_j(O_j(z))^2\le1\quad\text{for every }z.
\]

To see this, mix an infinitesimal amount of the point mass at \(z\) into \(P_0\). The second moment is linear, starts at one, and the squared mean has zero first derivative.

On the state \((000,111)\) only the old endpoint has negative score. Its probability must be \(1/8\) to give \(a=3/4\). Swapping gives \(1/8\) for the new endpoint. On \((111,112)\) only ABB panels using the repeated B pair have positive score. Their total weight must be \(1/8\) to give \(a=-3/4\). Permuting and swapping gives the same total for each of the six within-group pairs. Thus at least eight positive-probability arms are needed. At exactly eight, every weight is \(1/8\).

### Which eight-arm supports work

Make a bipartite graph with the three AAB panels on one side and the three ABB panels on the other. Join panels that share a cross pair. **A perfect matching is necessary and sufficient.** For sufficiency choose \(W_{\rm one}\) using the matched cross pair in each arm. The same pointwise cancellation applies. Necessity needs care because the per-state second-moment constraint alone need not bound each score by one.

Fix two vote values, correct \(c\) and wrong \(w\). For a mixed arm write \(g=\sigma h\), so both types have the same majority-first convention.

1. Give A exactly one \(c\) at role \(i\), and B all \(w\). Five known signed scores \(h\) sum to three. The B endpoint and three ABB arms each give \(+1\), and the AAB arm with majority \(ww\) gives \(-1\). Since \(d=1\), the remaining three scores must sum to three and have sum of squares at most three. Each equals one. In particular \(g(cw,w)=1\) for either location of the correct vote in any AAB majority.
2. Keep A and change B to all \(c\). Only the two AAB arms containing \(i\) in their majority are unknown. Their \(g(cw,c)\) values sum to \(2-2r_i\), where \(r_i\) counts the ABB arms whose singleton is \(i\). Their sum of squares is at most two. As \(r_i\) is integral, both values lie in \([-1,1]\). Exchanging groups and changing the sign of \(h\) gives both facts for ABB too.
3. In each mixed panel assign weight \((1-g(cw,c))/2\) to the cross edge from the indicated correct majority role to the singleton. Do this for both majority positions. These nonnegative weights sum to one. Indeed changing the singleton from \(w\) to \(c\) changes \(g\) by 0 at \(ww\), by \(-2\) at \(cc\), and by \(g(cw,c)-1\) at each split configuration. The three-way mixed difference must vanish since no other panel contains all three roles and the target has no interaction across groups.
4. For each cross edge, the total assigned weight is equal on the two sides by the vanishing cross-pair difference with all other votes fixed to \(w\). The two majority types enter that difference with opposite signs. The weights therefore transport one unit from each AAB panel to ABB panels sharing its edges, filling each ABB panel by one unit. Every set of left nodes must have at least as many neighbors, which gives a perfect matching.

Among the \(3^6=729\) ways to select one singleton per within-group pair, 387 have no matching, 300 have one and 42 have two. These counts treat roles as named. This characterization concerns the smallest fixed optimal designs only.

## Costs and scope

On the hard family the old and new endpoints hand off with probabilities \((1+\theta)/2\) and \((1-\theta)/2\). AAB and ABB release with probabilities \((1-\theta)/6\) and \((1+\theta)/6\), respectively, and every such mixed release is wrong. The endpoint wrong-release rates are \(1/3-2\theta/3\) and \(1/3+2\theta/3\). Both displayed nonadaptive designs thus average three calls, \(3/4\) routine labels and \(5/24\) wrong releases per arrival there. These are properties of a constructed difficult law. They are not forecasts for any deployment.

Equal information need not imply equal cost. For instance, if an interim disagreement can be labeled immediately, query the majority pair \(x,y\) first in a mixed arm using \(W_{\rm one}\). On handoff with \(x\) invalid or wrong, \(F=0\) and \(G(x,z)=1\) regardless of \(z\). Stopping preserves handoff and the score. This saves a call on one third of mixed arms on average on the hard family, giving \(11/4\) calls overall. A fixed budget, accounting for exposure, or requiring the two designs to have identical label opportunities changes the comparison. Nothing here proves optimality under those constraints or recommends routing real traffic through mixed panels.
