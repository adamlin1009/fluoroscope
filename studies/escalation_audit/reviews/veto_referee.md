# EA1 · Can one new vote protect an incumbent release?

**Independent analytic review, 28 December 2026 UTC.** I used no study cases. A single challenge on every release buys a useful one-sided guarantee. For estimating the signed difference with completion on review, it exceeds the budget of a full challenger on a third. After matching both costs, either design can win. There is an exact test for when a mixture can improve on checking full panels alone.

## What changes in service

Freeze each source's answer key and six potential votes. Preserve them across reveal orders and blind the remaining roles to the key, the votes so far and why they were called. Both policies release a valid unanimous answer or escalate. Write `W_O,W_N` for their wrong automatic release indicators, `D=W_N−W_O` and `Δ=E[D]`.

Run O on every arrival. Keep every O escalation and use that key to evaluate N. For provisional O releases, draw a size K and a uniform subset of K new roles independently of the hidden record. A discrepancy with O, including invalidity, vetoes automatic release before it happens. Otherwise ship O. For the point estimator, finish N on every escalation. With H the actual escalation indicator,

    W_live = (1−H) W_O ≤ W_O.

The number of O mistakes caught by the extra review is directly observed as the sum of `H W_O`. This protects wrong automatic decisions per arrival. It gives no guarantee for accuracy conditional on release, queueing delays, human errors, or future deployment of N. A veto spends a real extra review. The rule needs access beyond a single live triple.

**The incumbent check is necessary under a universal guarantee.** Suppose a service with no key before automatic release must satisfy `E[W_live] ≤ E[W_O]` for every distribution of the votes and key. Any positive-probability transcript releasing answer a must establish all three O votes equal a. A missing O vote can instead be invalid, forcing O review. For an O review choose a key different from a. For a conflicting unanimous O answer choose that answer as key. A point mass on either completion makes O's loss zero and gives the service positive expected loss. Thus even an expected guarantee over unrestricted populations precludes a genuine mixed release under a three-call cap. This argument assumes unseen roles are unconstrained and the key can take at least two values.

On an O release let k count all N votes differing from the answer. Let `t_j=P(K=j)`. Write

    q_j(k) = 1 − C(3−k,j)/C(3,j)
    q(k)   = Σ_j t_j q_j(k).

On O escalation use `q=1`. Return zero off review and `D/q` on review. All nonzeros have positive q if any nonempty challenge has positive probability. On the release branch k=0 forces D=0. A review reveals both k and D, hence the score has conditional expectation D and second moment `D²/q` on its support. Average q over the size lottery, including any unscreened mass. Weighting by the hit probability conditional on the realized size loses the zero-size arm's contribution.

## Match both bills

Everything below conditions on O release. Both completed designs otherwise pay for the same O calls, O reviews and N calls on O escalations. Let `M=P(k>0)>0`, `μ=E[k | k>0]`, and `R_j=E[q_j(k)]`. All costs are expectations. An operational hard limit needs a separate design.

| Challenge | Extra reviews | N calls including completion | Hit probability at k>0 |
|---|---:|---:|---:|
| All three on a random third | M/3 | 1 | 1/3 |
| One role on every release | Mμ/3 | 1+2Mμ/3 | k/3 |
| One role on a fraction λ | λMμ/3 | λ(1+2Mμ/3) | λk/3 |
| j roles on every release | R_j | C_j = j+(3−j)R_j | q_j(k) |

Under both caps the largest feasible λ is `1/c`, where `c=max(μ,1+2Mμ/3)`. If only reviews are scarce, use `c=μ`. Exact matching with unknown M and μ needs separate planning evidence. Never estimate a sampling probability from the same hidden outcomes it is meant to recover.

**Worst case.** Among uniform size lotteries with mandatory completion, the smallest hit probability over possible nonzero rows is `q(1)=E[K]/3`. With at most one expected call it is at most one third. Any positive probability of K=1 or 2 consumes extra completion calls when M>0, making this bound strict. Full on a third uniquely attains it. At fixed review cap M/3, the worst finite-batch design variance of the inverse-weighted score over compatible keys and vote configurations with given k frequencies is also minimized by full on a third. Indeed, all k>0 rows can have D=−1. For independent assignments Jensen's inequality gives `E[1/q | k>0] ≥ 1/E[q | k>0] ≥ 3`, attained by constant q. This result concerns the stated estimator and assignment class.

**Which design wins for a particular population?** Conditional on nonzero D in the release branch, let h be the harmonic mean of k and a its arithmetic mean. With independent assignments, the design variance of the estimated total is `Σ D²(1/q−1)`. The mean-square comparison per arrival for independent sources uses the same ordering. The largest feasible one-role design beats full on a third exactly when **h > c**. Moving a small share of traffic from full to that design helps exactly when **a > c**. For a mixture share x, the hit probability on nonzeros is `(1−x+xk/c)/3`. Compare the mean reciprocal at x=1 with x=0, or take its derivative at zero. No criterion is needed when all release-branch contrasts vanish.

For example, let the masses of k=0,1,3 be 1/4, 3/8, 3/8. Both designs at λ=1/2 cost one call and one quarter review per provisional release. Let O always issue b. Use N votes bbb, bba and aac respectively, where a,b,c are distinct answers. Give 1% of all items key a inside just one of the two mismatch strata and give the rest key b. Both examples have Δ=−0.01.

| Location of the 1% | Full on a third | One on half |
|---|---:|---:|
| Only k=1 | 0.02 | 0.05 |
| Only k=3 | 0.02 | 0.01 |

Entries are assignment variances of the total divided by the number of arrivals. If 40% of those nonzeros are at k=1 and 60% at k=3, one on half loses. A 20% mixture of that design with 80% full-on-a-third lowers the second moment to 98/99 of the baseline.

**Precision and live harm can disagree.** The one-role design at λ=1/c catches more O mistakes exactly when the arithmetic mean of k among O mistakes with k>0 exceeds c, assuming such mistakes exist. This follows by comparing `E[k W_O]/(3c)` with `E[1{k>0} W_O]/3`. Keep the same k frequencies, but put 1% of arrivals at k=1 with O wrong and 4% at k=3 with O correct and N unanimously wrong. Let all other rows have both losses zero. The harmonic mean on nonzeros is 15/7, exceeding c=2. One on half wins on variance but catches only half as many O mistakes. Report both quantities.

**Exact check for all size lotteries.** Let `u_j=E[q_j(k) | D²=1]` within the release branch. For a mixture vector z over j=1,2, form

    g(z) = z·u − max(z·R/M, z·C/3).

Some feasible lottery strictly lowers the second moment relative to full on a third iff the maximum g is positive. Check the two endpoints and the crossing of the two cost lines when it lies inside. To see why, add an infinitesimal mass ε of z, subtract `ε max(z·R/M,z·C/3)` from the full arm and adjust the unscreened arm. This is the smallest subtraction keeping both caps. The derivative of the second moment is `−9 P(D²=1) g(z)`. Convexity in the lottery makes the test global. The inputs involving D require independent planning evidence. Quotas across arrivals and linked sources need their own covariance calculation.

The crossing can matter. Take M=2/3. Let the frequencies of k=1,2,3 be (5,1,4)/10 among mismatches and (40,19,31)/90 among nonzeros. Both endpoint gains are zero. At equal mixing the gain g is 1/108. The feasible lottery `(t₀,t₁,t₂,t₃)=(49/75,1/40,1/40,89/300)` has mean reciprocal q on nonzeros about 2.99926, a mathematically strict but tiny gain over 3.

## A separate cheaper guarantee

If the sole goal is to prove strict improvement on a fixed batch, draw one N vote on **every** item, including O escalations. Skip completion. More generally let S be any nonempty subset of N read on that row, and let `W_S` be its wrong unanimous release indicator. Then

    D ≤ W_S − W_O = H (W_S − W_O) = U.

A wrong unanimous N answer requires the same wrong unanimity in S. Whenever service releases, S and O agree, giving zero without a key. This upper bound is sharp for each log. On review, complete missing votes to agree with S if S releases wrong. Otherwise N cannot release wrong. On a surviving release, all missing N votes can agree with O. With no N vote a surviving release permits D=+1. Thus one vote is exactly the minimum for excluding hidden regressions on every surviving release. Further observations can only tighten the upper bound. Fixed-batch sharpness assumes missing values can vary freely across rows.

A negative sum of U certifies strictly fewer N mistakes on the batch. For 900 independent challenges take nine wrong O answers with N votes (old,old,key) and 891 correct O answers matched by all N roles. One challenge everywhere and a full panel on exactly 300 randomly chosen arrivals both cost 900 N calls and three expected additional reviews. The former certifies the negative sign whenever it catches any dissent, with probability `1−(2/3)^9 ≈ 97.4%`. The latter cannot certify under unrestricted completions because every one of 600 unchecked rows admits +1. These are logical certificates on the recorded batch. A sampling-based test on future arrivals can behave very differently.

For independent identically distributed arrivals and a fixed rule and horizon, Δ≥0 implies `E[U]≥0`. Conditional on m nonzero U scores, the count of negative scores then has a binomial law with success probability at most 1/2. Its upper tail against a fair coin gives a valid one-sided test for Δ<0. It can have negligible power even for real improvements if the partial panel makes many mistakes that the full N would escalate.

The cheap rule cannot generally identify Δ. Even two N votes per arrival and every key can fail. Let O always release 0. With probability 8/9 the key is 0 and N is uniform on binary triples of even parity in one world and odd parity in the other. Otherwise the key is 1 and N is 111. Every pair with its key has the same law in both worlds, including adaptively selected pairs. The two contrasts are −1/9 and +1/9. The extra completion is doing real work.

## Prior art and scope

- [Thompson, *Adaptive Sampling in Graphs*, §3, pp. 15–16](https://web.archive.org/web/20241119204122id_/http://www.asasrms.org/Proceedings/papers/1998_003.pdf) gives the same hypergeometric intersection probability and network total divided by hit probability. Treat the dissenting roles on a release as a network with total D, allocating D/k to each dissenter and zero to the others. A first hit expands observation to the full item. This is a direct statistical precedent.
- [Yan et al., CVPR 2021](https://openaccess.thecvf.com/content/CVPR2021/papers/Yan_Positive-Congruent_Training_Towards_Regression-Free_Model_Updates_CVPR_2021_paper.pdf) train updates to reduce correct-to-wrong flips. [Ben-Michael et al., JASA 2025, Proposition 1](https://imai.sites.fas.harvard.edu/research/files/safe.pdf) give population safety relative to a baseline under a specified model class. Here unrestricted inputs and loss-free escalation make universal protection a direct restriction on what can be automatically released.
- [CO-OPS, 2018](https://pubmed.ncbi.nlm.nih.gov/29634439/) studied arbitration of discordant double readings. [Liu, 2026, v1 Appendix I](https://arxiv.org/html/2607.10139v1#A9) escalates a disagreeing pair to a larger model panel. Neither operational analogy establishes stable blind completion or perfect human labels here.
- [Balachandran, DISCERN v2, §4 and Appendix B](https://arxiv.org/html/2609.17560v2) scores both models before selecting disagreements. [Bui and Mai, §§3–4](https://arxiv.org/html/2611.26770v1) already study batch certificates with priced reviews and keys. The narrower issue here is how reading part of a unanimous challenger affects cost and the signs that can remain hidden while an incumbent keeps release authority.

[Exact checker](veto_referee.py) verifies 6,495 observable log classes over three answers and invalidity, plus the parity, resource and variance examples. From the repository root run `uv run --python 3.12 python studies/escalation_audit/reviews/veto_referee.py`.
