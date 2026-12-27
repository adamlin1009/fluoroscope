# Three stress tests for interpreting the results

Fresh independent statistical review of commit `107d851`. These are **constructed examples**. They use no model outputs. The lead agent verified all three with [independent code](cautions.py). None changes the two public decision rules. Run `python -m studies.review_or_resample.publication.cautions` in the pinned analysis environment.

## The lower bootstrap endpoint can exceed the observed policy difference

Take three tasks with the same counts as the transfer study, $n=420,1227,2000$. Every triple is valid. On each task create disjoint groups A and B of size $\lceil n/10\rceil$ each. Divide the remaining cases as evenly as possible between C and D. Assume signed gains over stopping of $0,0,+1,-1$ in these four groups, respectively. The first ranking orders A, C, B, D. The second orders B, D, A, C. Both allocate 10% to zero-gain cases. The observed contrast is exactly zero.

In a bootstrap draw let $a,b$ be the frequencies of A and B, and $q=n/10$ in review slots. Provided C and D can fill the remainder, the difference in percentage points on that task is

$$
\frac{100}{n}\{(q-a)_++(q-b)_+\}.
$$

A shortage of A shifts mass to gains. A shortage of B shifts mass to losses for the comparator. With $p=\lceil n/10\rceil/n$, the count $a$ is binomial with parameters $n,p$. Conditional on $a$, $b$ is binomial with parameters $n-a,p/(1-p)$. Sum these probabilities, multiplying across independent task draws before taking percentiles. The union bound for a shortage of C or D on any task is below $1.4\times 10^{-43}$. The code uses exact fractional quota arithmetic and double precision probabilities.

| Three-task mean difference in a resample | Ideal bootstrap probability |
|---|---:|
| Equal to 0 | 0.015390 |
| Strictly below 0.05 pp | 0.024610 |
| At most 0.05 pp | 0.026645 |

Thus the ideal 2.5th percentile is **+0.05 pp** despite exact equality in the sample. A finite Monte Carlo run may yield a different endpoint. The phenomenon depends on a jump in marginal gain near the cutoff. A fixed quota strictly inside a broad tie can instead be locally smooth. The example establishes a possibility, without diagnosing the real scores.

Tie-aware allocation is standard in [Yadlowsky et al., Appendix A.2](https://arxiv.org/pdf/2111.07966#page=24). Exact allocation at a fixed observed sample and repeated-sampling inference are separate problems. For a general treatment of differentiability and bootstrap consistency under stated assumptions see [Fang and Santos, Theorem 3.1](https://arxiv.org/pdf/1404.3763#page=15). We make no novelty claim for this warning. Show the point estimates, cutoff support, movements and independent task sensitivities alongside the registered percentile intervals. These intervals condition on a fixed suite, recorded calls and references. They cannot capture the choice of claim per paper, model refitting, new tasks or regeneration. SEM-TAB in particular uses the entire eligible paper frame.

## A panel can appear to rescue mistakes by copying

Assume one correct vote out of six. One reader always answers YES, one always answers NO, and the third copies its assigned draft. Thus the panel majority returns one random starting draft. Three starting votes are never majority correct. A start splits half the time and then one third of assignments are correct. Triggering on the split therefore yields $1/6$ correct. Matched random review yields $1/12$, while triggering on the complementary triple, stopping, and six votes all yield zero. Even a positive reviewer component of the complementary-trigger contrast does not establish evidence use. The same example can have an unsuccessful unaided panel if the third reader defaults to the wrong answer.

## Marginal overlap versus fixed-size lotteries

With 20 valid cases and two slots, one policy takes A plus a uniform draw from B and C. A second takes two uniformly from B, C, D, E. The sum of the smaller inclusion probabilities is one. But when the second draws D and E the overlap must be zero. Even maximal coupling of the two uniform subset lotteries reaches only $5/6$, as enumeration confirms. Use the sum of minima as a marginal upper bound for exact-size allocations. Under expected quotas with independent uniforms per item shared across policies this bound is attainable. Neither coupling affects expected net yield.
