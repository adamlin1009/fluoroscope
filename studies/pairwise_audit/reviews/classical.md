# PA1 review · What the assignment test adds

**27 December 2026 UTC · Independent design review before seeing PA1 estimates.** I would reject a novelty claim for the voting theorem or the copying example. The most useful claim concerns a scheduler. For a fixed bank with isolated readers, the two comparisons each exhaust a meaningful class of assignment policies. This gives an operator a way to test the consequences of a change using existing responses.

I searched published work and preprints on classifier fusion, correlated juries, limited independence, voting with repeated evidence, redundant ML systems, Latin squares and LLM co-failure. I checked the primary texts below. This search found exact predecessors for the **vote laws** and the **designs** separately. I did not find a study combining private draft assignment, pair matching within each question, and priced acceptance of either unanimous binary verdict. Priority remains uncertain.

## The reversal is already in a classifier table

[Kuncheva, Whitaker, Shipp and Duin, ICPR 2000, Tables 3–4](https://lucykuncheva.co.uk/papers/lkICPR00.pdf#page=2) enumerate synthetic three-classifier outputs and discuss triple dependence. Their [2003 journal paper](https://lucykuncheva.co.uk/papers/lkpaa.pdf#page=5) retains the examples. Compare these rows of Table 3. For **each named pair**, the counts for both correct, first alone correct, second alone correct and both wrong are $(4,2,2,2)$ out of ten.

| Row | Majority correct | Unanimous | Unanimous and wrong | Error given unanimity |
|---|---:|---:|---:|---:|
| 21 | 4/10 | 4/10 | 0/10 | 0/4 |
| 19 | 6/10 | 4/10 | 1/10 | 1/4 |
| 14 | 8/10 | 4/10 | 2/10 | 2/4 |

The last three columns are my deductions for binary verdicts. With multiple wrong answers, all classifiers can fail without agreeing. The rows match pair laws across synthetic objects. PA1 enforces matching inside each item and start. [Hong and Page](https://link.springer.com/article/10.1007/s00199-024-01570-z) characterize majority performance at fixed *average* ability and pairwise disagreement. The older table already supports the stronger named-pair counterexample.

Two further results leave little mathematical room. [Wen and Machida, §IV.D.3](https://www.sd.cs.tsukuba.ac.jp/papers/dsc2022-wen.pdf#page=5) give majority failure as the sum of pair failure probabilities less twice triple failure for three ML models with three inputs. Their subsequent conditional independence assumption is unnecessary for this identity. [Chen, Proposition 3 and Appendix B](https://arxiv.org/pdf/2606.27288#page=22) explicitly gives different all-wrong probabilities under identical pair error laws for LLM ensembles. See the [parallel review](ai_prior.md) for its binary consequences.

## Even the two copying laws have precedents

Let $q_j$ denote the probability of $j$ errors. With two right drafts and one wrong draft, literal copying induces the following exchangeable laws. These are my parameter substitutions in the cited sources.

- **A** gives $(q_0,q_1,q_2,q_3)=(2,6,0,1)/9$. This is the attaining family in [Diakin, §6.2, p. 10](https://hexagonmath.org/pdf/2612.00939v3#page=10) at $h=1$, $b=2$, $k=3$, $p=2/3$. This AI-assisted December 2026 Hexagon preprint optimizes inference from anonymously replicated votes.
- **B** gives $(3,3,3,0)/9$. Substitute $a=1/3$ into the [three-juror table in Kaniovski, §2](https://serguei.kaniovski.wifo.ac.at/fileadmin/pdf/condorcet_inv_corr.pdf#page=3), which credits Berend and Sapir. Each mixed profile has mass $1/9$, all correct has mass $1/3$, and all wrong is impossible.

The sharp width also follows from earlier theory. When every binary response row varies, mark its unique exceptional slot. The three indicators for receiving those slots have probability $1/3$ each and are independent in pairs. Specializing [Natarajan, Ramachandra and Tan, Corollary 4, Theorem 9 and Lemma 12](https://arxiv.org/pdf/2211.01596#page=6), the mass of **each individual pattern** with zero, one, two or three marks is respectively

$$
1/3-t,\qquad 1/9+t,\qquad 1/9-t,\qquad t,
\qquad 0\leq t\leq 1/9.
$$

Each correctness bit is its mark or the complement. Thus the all-wrong cell moves by $\pm\Delta t$ and majority accuracy by $\pm2\Delta t$ in the same direction. The extra check for PA1 is attainability *on the slots*. The three residue classes of the slot sum modulo three are standard strength-two orthogonal arrays, obtained by taking both coefficients equal to one in [Tsai, Gilmour and Mead, Eq. 3](https://web.ntnu.edu.tw/~pwtsai/latins.pdf#page=3). One class contains the exceptional triple and the other two omit it. This attains both endpoints without imputing hypothetical votes.

## Which scheduler changes are fully covered?

These are deductions for the [locked lotteries](../plan.md). Let $e,b,d$ be the probabilities of using one, two and three distinct slots. Every pairwise-uniform scheduler has one agreeing pair **in expectation**, so $3e+b=1$ and $d=2e$. The expected number of distinct slots is $2+e$. Thus A and B use $7/3$ and $2$ slots on average. Equal per-reader token expectations do not guarantee equal caching costs.

1. **Schedulers invariant under common relabeling of slots.** For each fixed start, require the assignment law itself to be unchanged by every common slot permutation. The probability of each specific pair being the unique matching pair is $1/3-e$. Within each equality pattern, relabeling acts transitively. The entire law is therefore $\lambda A+(1-\lambda)B$ with $\lambda=3e$. No reader symmetry assumption is needed.
2. **Schedulers that never send one slot to everyone.** Setting $e=0$ forces $d=0$. Write $p_i(r,s)$ for the probability that reader $i$ gets $s$ while the others get $r\ne s$. Pair balance requires $p_i(r,s)+p_j(s,r)=1/9$ for $i\ne j$. Holding $j$ fixed and comparing the other two readers shows $p_i$ is independent of $i$. Equal slot pairs require $\sum_{s\ne r}p(r,s)=1/9$. Hence $p(r,r+1)$ is a common $w$ modulo three, and $p(r,r-1)=1/9-w$. The full class consists of mixtures of B+ and B− with forward weight $9w$.

Both arguments apply to event masses including failures. With the same mixture weight across starts, the absolute value of the **pooled signed** difference gives the width of the population range for its class. For conditional risk, mix the accepted-error and coverage masses separately before dividing. With both endpoint coverages positive, the ratio also stays between its endpoint values. An average of absolute event changes permits different endpoint choices by start. A scheduler using draft contents or slot-specific features can break the first symmetry. The second result still holds if it forbids sharing one slot among all three and retains exact pair balance.

## Decision

The [old scorer](../../drafts/reference/fluoroscope_drafts.py) already suffices to recover the original complete-grid signed majority contrast. For event masses with identical support and weighting, $2(A-B)=\text{shared}+2\,\text{distributed}-3\,\text{independent}$. The [earlier experiment](../../draft_eval/assessment.md) also tested copying. [DV1c](../../draft_visibility/switch.md) studied changing one draft. Here the plausible advance is measuring the signed risk and cost of these whole classes of schedulers on natural splits. I would fund confirmation only if the predeclared practical threshold, alternatives and writer checks support a real decision. A large absolute change with a small or unresolved pooled effect would warrant a narrowly scoped audit finding.
