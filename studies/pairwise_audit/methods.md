# What does matching pairs buy?

[Decision recorded before the comparison](plan.md) · [Finite census](design.py) · [Independent recount](reviews/direct.py) · [Results](README.md)

Consider one fixed question, one writer and a valid 2–1 split of three of its six recorded drafts. The reader rows have fixed names. Column numbers are the three original slot indices in increasing order, renamed 0, 1, 2. Equal texts keep distinct slots. An entry is the recorded private response of that reader to that draft and the common source. A failed ballot is an outcome. The intervention changes only the joint distribution of the three column indices.

## 1. What stays fixed

Write the indices as $i,j,k$ in reader order. Arithmetic on slots is modulo three. The planes $i+j+k=0,1,2$ are three disjoint strength-two orthogonal arrays. Each has nine points. Fix **any** two coordinates and there is exactly one choice of the third per plane. Plane zero is exactly the three all-same and six all-different assignments. These are A. Planes one and two are the cycles B+ and B−. With repeated slot $r$ and singleton $s$ the sum is $s-r$ modulo three. B averages the cycles.

Every ordered pair of reader slots therefore has mass $1/9$ under all four laws, as under independent draws with replacement. Mapping each slot to its fixed recorded response preserves every pair table, including failed votes and errors. This holds **within the start**, before pooling or consulting the answer. A single deployment draw need not match frequencies. Private isolated responses are essential. If a reader can see other assignments or reacts to team messages, the table need not specify its response.

All expectations of sums of one-reader or two-reader functions are invariant. A cache shared by all three, the largest of three service times, or a complaint that the three readers saw only one draft can depend on the full assignment. One or three slots appear in A, exactly two in B. The expected number of distinct slot IDs is $7/3$ versus $2$. Either cycle holds it fixed at two. Slot IDs measure exposure, not the number of independent sources of information.

Let $S,D,I$ mean one shared draft, a random permutation and three independent uniform draws. For every **linear** quantity with the same eligibility, weights and handling of failures,

$$
A=(S+2D)/3,\qquad I=(A+2B)/3,\qquad A-B=(D-S)-\tfrac32(I-S).
$$

This recovers the signed complete-grid contrast from the old published comparisons. It does not reconstruct the mean **absolute** change across starts or a ratio from reported conditional rates.

## 2. Complete binary tables

Write $X_i$ for the indicator that reader $i$ is correct. Let $S_1$ and $S_2$ be the expected sum of these indicators and expected sum of their three pair products. Put $T=P(CCC)$, $W=P(EEE)$, $U=T+W$ and $M=P(\text{majority correct})$. For zero, one, two or three correct votes, the pair-product sum is zero, zero, one or three. Inclusion–exclusion gives

$$
M=S_2-2T,\quad W=1-S_1+S_2-T,\quad U=1-S_1+S_2,\quad M=S_1-1-U+2W.
$$

Pair matching fixes both sums. For $\Delta=A-B$ or any two pair-matched laws,

$$
\Delta U=0,\qquad \Delta M=-2\Delta T=2\Delta W,\qquad
\Delta P(\text{correct}\mid\text{unanimous})=-\Delta M/(2U)
$$

when $U>0$. The two directions reflect one identity. On any collection of complete grids these formulae hold after pooling with common weights, using pooled $U$. The accepted source mix is also fixed in expectation. This does not turn unanimity into a confidence score. With several possible wrong answers all-wrong and unanimous-wrong can differ.

**Check on literal copying.** Suppose two drafts are right and one wrong. Each reader is right with probability $2/3$ and every named pair jointly right with probability $4/9$. Counts with 0, 1, 2, 3 wrong answers are $(2,6,0,1)/9$ for A and $(3,3,3,0)/9$ for B. Thus $M$ is $8/9$ versus $2/3$, $U$ is $1/3$ in both and accuracy among accepted answers is $2/3$ versus 1. A gives the lone wrong draft to all three with probability $1/9$. B can give it to two but never three. Reverse which verdict is right and the signed differences flip. With literal copying, $\Delta W=(2\,\mathbf 1\{\text{writer majority right}\}-1)/9$.

## 3. Which tables can move?

With one constant row the other two rows have identical joint laws under the matched policies. This fixes *every* panel event. Otherwise a binary row has an exceptional slot $z_i$. Each correctness indicator is a constant plus $s_i\,\mathbf 1\{\text{slot}=z_i\}$ with $s_i=\pm1$. In the expansion of the triple product, terms containing at most two indicators cancel. Write $s=\prod_i s_i$. Only the mass assigned to the tuple $z$ survives.

$$
\Delta T=s\{P_A(z)-P_B(z)\},\qquad
|\Delta M|=\begin{cases}
2/9 & z\text{ all equal or all distinct},\\
1/9 & z\text{ uses two slots}.
\end{cases}
$$

A reference reversal negates the majority change. Its magnitude equals the absolute change in YES-majority probability. Any pair-uniform law assigns at most $1/9$ to $z$ by a single pair constraint. One of the three planes reaches this bound and two attain zero. Hence **2/9** is the sharp width for majority correctness on a varying grid, zero otherwise. This is an oracle choosing endpoints separately on each grid, potentially after seeing the answer.

**Why the older comparison misses some.** With two varying rows the third vote fixes whether the reduced decision uses AND or OR. For two specified exceptions, the probability of both under S is $1/3$ if their slots agree, otherwise zero. Under D it is zero or $1/6$ respectively. Matching their marginal probabilities therefore cannot cancel that two-row contrast. With three varying rows the old contrast vanishes exactly when the exceptions use two slots. A short finite proof is to complement rows as needed and enumerate the eight signs for each of the 27 exceptional tuples. Alternatively, for votes $v_i\in\{-1,1\}$, majority equals $(v_1+v_2+v_3-v_1v_2v_3)/2$. The single terms cancel under S and D. Up to an overall sign the product is $(-1)^{\#\text{exceptions hit}}$. For all-equal exceptions the product expectations under S and D are $1/3,-1$. For all-distinct exceptions they are $-1,-1/3$. For two distinct exceptions they are both $1/3$. This proves the criterion. The two cycles move exactly on the complete grids missed this way.

[Direct enumeration](tests/test_design.py) counts 36, 72, 296, 72 and 36 binary tables with $\Delta M$ respectively $-2,-1,0,1,2$ ninths. There are 144 previously missed tables out of 512. These are counts of equally weighted hypothetical tables, separate from the empirical prevalence.

## 4. A sharper limit on the phrase “pairwise audit”

The ordinary pair table under A or B is a product of two empirical row distributions. To recover the **counterfactuals** one needs additional information about the common slot alignment and the rule. Merely knowing that two deployed panels have these matched pair laws cannot tell their risks apart. Logging the rule makes a switch detectable. Logging the same-slot summaries below makes it measurable on this three-slot bank even after discarding the column order.

Pick an ordered target output triple, with each coordinate YES, NO or missing. Let $f_i(s)$ indicate that row $i$ emits its target in column $s$, and take expectations over one uniform column. Expanding the product gives

$$
P_A(\text{target})-P_B(\text{target})
=\tfrac32 E_s\left[\prod_i(f_i(s)-\bar f_i)\right].
$$

In fact $I$ gives the product of row means, and $B$ gives half of $\sum_{\{i,j,k\}}\overline{f_i f_j}\,\bar f_k-\overline{f_1 f_2 f_3}$, summing over the three choices of singleton $k$. Substitute in $A-B=3(I-B)$. For the all-error event this is a third centered product across *slots*. All-correct and mixed cells follow by changing the target. This is a finite-table identity. Conditioning on a writer split does not turn it into an unbiased population cumulant estimator.

**Exactly which counts suffice?** Retain a separate 3 × 3 histogram for each reader pair, built by matching them on the **same slot** three times on this question. Let $r,s,t$ be the three individual target counts and $u,v,w$ the aligned counts for pairs 12, 13, 23. Write $h$ for the unknown all-three count. The eight cells of the binary hit table are nonnegative precisely when

$$
\max(0,u+v-r,u+w-s,v+w-t)\le h\le
\min(u,v,w,3-r-s-t+u+v+w).
$$

Both bounds are integers. Two feasible values would differ by at least one, adding at least one to four parity cells and subtracting at least one from the other four. The total would have to be at least four. There are just three slots, so $h$ is determined. This is a special case of classical constraints on [integer contingency tables](https://www.stat.cmu.edu/~arinaldo/papers/IMA_final.pdf#page=4) and the [minimum nonempty trade of volume four at strength two](https://arxiv.org/abs/1810.02296). It is a deduction for this audit, with no claim to a new combinatorial theorem.

Set $L=ut+vs+wr$. Counting all slot triples, then those with one or more equalities, yields the following **counts** for the target.

| Shared / 3 | Distributed / 6 | A / 9 | B / 18 | Independent / 27 |
|---:|---:|---:|---:|---:|
| $h$ | $rst-L+2h$ | $rst-L+3h$ | $L-3h$ | $rst$ |

The [small standard-library implementation](audit.py) reconstructs every output cell, checks a joint witness and needs no label to get the two possible changes in wrong unanimity. For a copy example where the draft verdicts are YES, YES, NO, run from the repository root.

```python
from studies.pairwise_audit.audit import aligned, change

pairs = aligned(((1, 1, 0),) * 3)
print(change(pairs))  # units of 1/18, including both possible unanimous errors
```

- **Why all three pairs?** For an all-zero target, rows 011, 101, 101 versus 011, 101, 110 agree on every single marginal and the aligned 12 and 13 tables. Their A−B shifts are −1/18 and +2/18. The missing 23 alignment matters.
- **Why three slots?** On four equal-weight slots take the four even-parity binary columns versus the four odd-parity columns. Each pair sees all four binary pairs once. Only the even set includes 000.
- **Why only unordered rules?** Common slot transposition preserves all aligned counts and interchanges the cycles. B+ and B− need a retained orientation. Marginalized or noisy aggregate tables over a mix of starts cannot substitute for these exact per-start counts.

[Exhaustive tests](tests/test_audit.py) recover five joint laws on all 19,683 ternary tables. They give 1,000 different collections of ordinary pair summaries and 3,654 aligned summaries, as many as the unordered multisets of three of the 27 possible columns. A system already retaining nine aligned responses can replay the rules directly. The summaries save neither those nine calls nor the need for an independent reference where the verdict matters. They are almost a reconstruction of the record and should be protected as such.

## 5. Failures and acceptance

Let C, E and F denote a correct, erroneous or unavailable vote. An assignment with **any** F defers, even with two agreeing votes. $M_X$ is the mass of issued majorities for $X$ in $\{C,E\}$, $T_X$ its unanimous mass and $H_X$ the mass of exactly two X and one failure. Summing pair matches for X gives $M_X+2T_X+H_X$. Thus

$$
\Delta M_C=-2\Delta T_C-\Delta H_C,\qquad
\Delta M_C-2\Delta W=-2\Delta U-\Delta H_C,\qquad
\Delta P(\text{defer})=\Delta P(FFF).
$$

The last result follows from inclusion–exclusion. Let $R$ be the event of at least two failures and no error. If $a,f$ count correct and failed votes, the per-assignment indicator combination $M_C+U-2W-\mathbf1_R$ equals $(a-1)(1-f)-f(f-1)/2$. Each term depends only on singles and pairs. Hence $\Delta M_C+\Delta U-2\Delta W=\Delta P(R)$. The absolute remainder is at most the expected number of failed pairs, common to both laws. If at most one reader can fail, the remainder is zero. Equal issuance alone does not imply equal unanimity.

The exact census finds **11,448** tables where using the binary reversal on ternary data gives a wrong answer. The [independent mathematical review](reviews/theory.md) gives a mixture reversing the apparent sign even with equal issuance and coverage. For $W$ alone, project each row to the indicator of an issued error. Its product remains valid with F. The only possible absolute differences are zero, 1/18 and 1/9. Replacing every missing ballot by a correct vote preserves this event.

**Safeguards.** Replace one fixed reader’s three responses by that reader’s common archived unaided response. This is a constant row, so the *entire* ordered response distribution matches under all pair-uniform laws, failures included. Mixtures with the same reader weights independent of routing inherit this property. Choosing a pair independently in advance and accepting only two matching issued votes has the same invariance with two calls. On a complete grid the latter issues all unanimous decisions and one third of split majorities in expectation. On a failed grid it can issue if its chosen pair is available. See the [characterization and tradeoff](reviews/theory.md). A constant but inaccurate rule also passes the invariance test.

## 6. How much could a fixed rule change?

Let $e,b,d$ be probabilities of using one, two and three distinct slots. Every pair of slots agrees with probability $1/3$. Counting equal pairs, $3e+b=1$, so $d=2e$.

1. With symmetry under common slot renaming, each named pair has probability $1/3-e$ of being the only equal pair. Slot renaming acts transitively within each equality pattern. This forces the mixture $3eA+(1-3e)B$. A and B bracket the whole anonymous class, even if readers have different abilities.
2. Forbid all three reading the same slot and $d=0$ follows. Let $p_i(r,s)$ be the mass with reader $i$ alone receiving $s\ne r$. Pair balance gives $p_i(r,s)+p_j(s,r)=1/9$ for each $i\ne j$. Comparing the two choices of $i$ for fixed $j$ removes reader dependence. Now $\sum_{s\ne r}p(r,s)=1/9$, so $p(r,r+1)$ is constant across $r$. These are exactly mixtures of the two cycles.
3. Without symmetry, [optimize](stress.py) a 27-cell nonnegative array with every axis line summing to $1/9$. First average each event by deterministic assignment over the population. Then minimize and maximize its dot product with **one** such law. Check primal feasibility, dual bounds and all vertices from the [separate integer construction](reviews/limits.md). A common law cannot choose anew by writer, question, draft content or truth. The [writer-specific relaxation](challenge.py) allows one rule per writer. These are retrospective feasibility bounds.

For the sampling diagnostic, form every vertex's wrong-unanimity mass $v$ and each source bootstrap vector $v^*$. The 95th percentile of the range of $v^*-v$ is an approximate simultaneous radius for all vertex differences. The width's error is bounded by the maximum difference of centered errors. Add and subtract this radius, truncating the lower endpoint at zero. This is a post-result check on the suite, with **no** coverage guarantee for a deployment population. Naively bootstrapping an optimized maximum can exaggerate the minimum attainable risk spread.

## 7. Estimation and sensitivity

Every input contributes 20 starts per writer, including invalid triples, unanimous writer stops and valid splits. All procedures share the first two actions. Scoring uses the original verdicts, with constrained recovery in a separate table. On a split, integrate the lottery exactly in units of 1/54, then integrate any additional lotteries over blind identity or shuffles. Integrate over starts within a writer and question. For any start quantity $Z$ use

$$
L(Z)=\frac{1}{5}\sum_{t=1}^5\frac{1}{n_t}\sum_{i=1}^{n_t}
\frac{1}{2}\sum_w\frac{1}{20}\sum_s Z_{tiws}.
$$

For the indicator $G$ of a valid split, the stage contributes $L(GW)$ per screened input, $L(GW)/L(G)$ per split and $L(GW)/L(GU)$ per unanimous reviewed decision. The combined service adds the common erroneous writer stops to the first numerator and all writer stops to automatic coverage. The three reported majority event masses sum to one among splits and for the complete service. For the escalation stage alone they sum to the trigger rate. Single-answer and agreement-only baselines use their own issuance for automatic acceptance.

Within a population with both risks $r=W/U$ defined, thin uniformly to $q=\min(U_A,U_B)$ for a descriptive equal-coverage comparison. The difference is $q\Delta r$. Pool first. The split-mass difference also satisfies $\Delta W=\bar U\,\Delta r+\bar r\,\Delta U$, using arithmetic means over arms. Thinning does not equalize which inputs issue. If either denominator vanishes, ratio-based contrasts are marked undefined. Matched mass would be trivially zero at zero target coverage. We do not use the minimum's nondifferentiable point for a decision.

**Sampling.** Resample linked source components with replacement within each task, normalize by represented input counts, then recompute the full functional. Use the same draw for both writers, every start, all responses and policies. No source spans tasks. Primary seed 731301, 10,000 paired draws, 2.5 and 97.5 percentiles with linear interpolation. Withhold an interval if any draw lacks its denominator. All secondary intervals are pointwise except explicitly marked simultaneous diagnostics. A sparse or constant result cannot certify equivalence. These intervals condition on five fixed tasks, recorded generations and supplied labels. [Independent recount](reviews/direct.py) uses a different seed and row representation.

**Absent votes.** Hold eligibility fixed. Within each six-slot writer bank enumerate a common binary value for each missing reader cell used on any split. Apply the same value to all relevant starts and arms. Add weighted extrema over independent banks. For a conditional risk contrast, completed grids have common coverage. For a trial ratio $x$, maximize the weighted sum of $\Delta W-xU$ over fills per bank and add. The root gives the upper endpoint if the minimum denominator is positive. Use minima for the lower endpoint. [The independent solver](reviews/validate_limits.py) checks exact rational roots. The looser additive outer intervals allow contradictory fills in overlapping starts. These are identification ranges under hypothetical completion, separate from sampling intervals or the recovered channel.

**Reference sensitivity.** Collapse each question's entire weighted contribution first. A reversed reference changes $w=\Delta W$ to $u-w$ for $u=\Delta U$ and swaps correct and wrong majorities. Rank the changes in each adverse direction, at both the question and linked-component levels. For label-independent prioritization, the two possible wrong-unanimity differences are the changes in unanimous YES and unanimous NO. Their absolute difference $|u-2w|$ uses no reference. Sum those widths for the worst-case unresolved range. Resolving the largest widths first is optimal for a fixed number of equal-cost binary decisions with no restrictions on the remaining labels. Different targets give different rankings. This calculation omits sampling error and adjudication mistakes.

**Verdict alignment.** Let $z$ be a reader's indicator of an issued error, indexed by the minority draft 0 and two same-verdict drafts 1 and 2. Write $k_i=2z_{i0}-z_{i1}-z_{i2}$ and $h_i=z_{i1}-z_{i2}$. Expanding the centered product in section 4 gives

$$
\Delta W = k_1 k_2 k_3/72 -
(k_1 h_2 h_3+k_2 h_1 h_3+k_3 h_1 h_2)/24 .
$$

Independent within-row swaps of columns 1 and 2 remove the second term in expectation. [The implementation](replay.py) checks this against all eight arrangements per split. Changing slot order globally swaps the orientation of the cycles. Identical columns preclude any cycle gap. A nonzero cycle gap therefore requires variation that a deterministic verdict-only map cannot express, but random responses can produce it.

**Deployment.** Conditional on escalation, charge $L_c=W+c(1-U)$ for accepting unanimous votes, or $P(\text{issued wrong majority})+cP(\text{defer})$ for accepting all issued majorities. $c$ is total downstream loss per referral relative to a unit error, including any downstream errors. A referred case gets no second credit. Add measured allocation cost divided by the assumed error price only in the priced sensitivity. At $U>0$, an unpriced unanimous policy beats referring everything only for $c>W/U$. Find the lower envelope of lines for $0\le c\le1$. On each segment of the simpler comparator envelope, the minimum across candidate laws minus the comparator is concave and takes its minimum at an endpoint. Checking all those endpoints is sufficient even if the optimizer changes between them. For a fixed rule's A−B loss line, [endpoint bands](results/loss_bands.csv) spend half the tail budget at each endpoint and interpolate. They give separate approximate simultaneous bands over $c$ for each rule. The selected lower envelope has no such guarantee.
