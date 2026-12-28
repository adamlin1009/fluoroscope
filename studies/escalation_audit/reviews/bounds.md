# What routine feedback identifies with two disjoint panels

The sharp interval can exclude zero in some populations. In others, even a
known answer distribution and positive review rates leave the direction
unresolved. The [implementation](../bounds.py) returns population endpoints
for new minus old wrong automatic releases **per arrival**. Multiply both
endpoints by 1,000 for the study's reporting units.

## Observations and assumptions

Work in one preassignment stratum. Random assignment gives each panel the
same truth distribution $p$. Every disagreement or invalid ballot goes to
review and reveals the true answer. Each other triple releases its common
answer. For arm $a$ and class $j$ let

$$
u_{aj}=P(\text{release }j\mid a),\qquad
h_{aj}=P(\text{review},Y=j\mid a),\qquad c_a=\sum_j u_{aj}.
$$

These are joint masses on all arrivals in the arm. A feasible common $p$
has $\sum_j p_j=1$ and $p\ge m=\max(h_o,h_n)$ coordinatewise. Such a $p$
exists exactly when $\sum_j m_j\le 1$.

Given $p$, the missing table $x_{ajy}$ of releases by answer and truth has
row totals $u_a$ and column totals $q_a=p-h_a$. Both sum to $c_a$. Every
nonnegative completion with those margins is possible. Keep the observed
reviewed triples and truths intact, add each release as a unanimous triple,
then couple the two arm laws independently conditional on truth. This
constructs one joint world for disjoint roles. It requires no independence
assumption about the actual voters. Observed pairings, shared voters or
restrictions on responses would need a different feasibility argument.

## A known and stable answer distribution

For fixed $p$, the largest and smallest possible **correct** release masses
in arm $a$ are

$$
C_a^{\max}=\sum_j\min(u_{aj},q_{aj}),\qquad
C_a^{\min}=\sum_j[u_{aj}+q_{aj}-c_a]_+,
\qquad [z]_+=\max(z,0).
$$

For the maximum, fill the diagonal up to each cell's limit. The remaining
row and column supports are disjoint. For the minimum, row $j$ can send at
most $c_a-q_{aj}$ off its diagonal. At most one row has a positive deficit.
Reserve its deficit on the diagonal. In the residual problem every row plus
its corresponding column is at most the residual total. This suffices by
the transportation cut condition, since any two distinct rows together can
reach every column off the diagonal. The single-class case follows directly.

Write $A=u_o+h_o$ and $B=h_n+c_n-u_n$, adding the scalar $c_n$ to each
coordinate. Subtracting the smallest old error from the largest new error
gives the upper endpoint

$$
U(o,n\mid p)=c_n-\sum_j\big([A_j-p_j]_+ + [p_j-B_j]_+\big).
$$

The lower endpoint is $-U(n,o\mid p)$. Supply an external prevalence vector
through `prior=` only if its stability is defensible. Estimating this vector
from hidden labels would change the information available to the evaluator.
An uncertain historical estimate also requires its own uncertainty analysis.

## An unrestricted common distribution

Let $\ell=\min(A,B)$, $t=\max(A,B)$ and $D=\sum_j[A_j-B_j]_+$. The penalty
subtracted from $c_n$ equals $D$ plus the sum of the distances of $p_j$ to
the intervals $[\ell_j,t_j]$. Since $m\le t$ and $\sum_j t_j\ge\sum_j A_j=1$,
start at $M=\max(m,\ell)$. If $\sum_j M_j\le 1$, increase coordinates up to
$t$ until the sum is one at zero distance cost. Otherwise remove exactly
$\sum_j M_j-1$ without crossing $m$. Each unit removed costs one and any
feasible solution must incur at least that cost. Using
$D=1-\sum_j\ell_j$ and $m\le t$ gives

$$
U(o,n)=c_n-\max\left\{
\sum_j[A_j-B_j]_+,\quad
\sum_j[m_j-A_j]_+ + \sum_j[m_j-B_j]_+
\right\}.
$$

The lower endpoint is $-U(n,o)$. Both extrema are attainable, and mixtures
of their worlds give the entire interval. With integer counts the allocations
can use whole items at each extreme. A finite bank need not realize every
intermediate real number.

For several strata with unrestricted prevalence in each, average the lower
and upper endpoints separately with the target stratum weights. A known
**pooled** prevalence couples the strata and cannot generally be substituted
for each conditional distribution.

## Two synthetic examples

* Both arms review 10% of arrivals with truth 0 and 10% with truth 1.
  Each releases 0 on 40% and 1 on 40%. Even fixing $p=(0.5,0.5)$ allows
  $[-0.8,0.8]$. One arm can be entirely correct on releases while the other
  is entirely wrong. Swapping them preserves every observed margin.
* Old reviews 70%, all with truth 0, and releases 0 otherwise. New reviews
  20%, all with truth 0, and releases 1 otherwise. The contrast equals
  $2p_0-1.2$ for $p_0\in[0.7,1]$, giving $[0.2,0.8]$. An external
  $p_0=0.9$ would identify the contrast as $0.6$.

## Sampling uncertainty

These endpoints assume exact observable laws. Sampling noise can even make
the empirical handoff masses incompatible with any common prevalence.
The code rejects such inputs. Do not use the plug-in interval as a 95%
decision rule.

A conservative extension for **independent iid validation samples** follows
from the same formula. For a class set $S$, use $v(S)=\sum_{j\in S}v_j$.
For any fixed sets $S,T$, either expression below upper-bounds the upper
endpoint, since sums of positive parts dominate sums over arbitrary subsets.

$$
c_n-A(S)+B(S),\qquad
c_n-h_n(S)+A(S)-h_o(T)+B(T).
$$

Indeed $[m-A]_+=[h_n-A]_+$ and $[m-B]_+=[h_o-B]_+$. On independent training
data select one expression and its sets for each direction. On validation
data estimate it as a sum of two arm means. An item's contribution to
$A(S)$ is the indicator that the released or reviewed answer belongs to
$S$. Its contribution to $B(S)$ is the reviewed-label indicator for $S$
plus $|S|$ times the release indicator minus the release-in-$S$ indicator.
For arm sample sizes $n_a$ and score ranges of widths $w_a$, add

$$
\sqrt{\tfrac12\log(2/\alpha)\big(w_o^2/n_o+w_n^2/n_n\big)}
$$

to each direction's validation estimate. Hoeffding's inequality conditional
on training and a union bound cover both upper bounds simultaneously with
probability at least $1-\alpha$. Negate the reversed bound for the lower
endpoint. Use the full possible score ranges, including unseen answers.

For **uniform complementary assignment on a fixed bank** use a different
radius. Write $x_i,y_i$ for the two fixed scores, observed only in their
assigned arm. The error of the sum of arm means is the old-sample mean of
$z_i=x_i-(n_o/n_n)y_i$ minus its bank mean. That sample is uniform without
replacement. The corresponding Hoeffding radius is therefore

$$
\big(w_o+(n_o/n_n)w_n\big)\sqrt{\log(2/\alpha)/(2n_o)}.
$$

Both extensions require positive arm sizes and choices fixed independently
of the validation assignments. For a prespecified finite family of $L$
candidate expressions per direction, replace $2/\alpha$ by $2L/\alpha$ in
each radius before taking the smallest upper bound per direction. This
permits choosing among them on the validation rows. Clustered assignment
requires a separate calculation. These extensions are illustrative and
are outside the population functions.

## Reproduction

`sharp_bounds(old_votes, new_votes, y, classes=None, *, prior=None)` takes a
complete replay table as an oracle for the **two separate marginal laws**.
It reads each arm's truth only on that arm's handoffs. Unobserved classes
add zero to the unrestricted formula, so sparse numeric codes are compressed
before counting. The optimization is linear in the number of classes.
`sharp_bounds_from_masses(old_release, old_handoff, new_release, new_handoff, *, prior=None)`
accepts those four probability vectors directly. Floating-point checks use
an absolute tolerance of $10^{-12}$ around zero. The unrestricted replay
uses integer counts until the final division.

The [tests](../tests/test_bounds.py) enumerate 30,645 unordered populations
with $(\text{classes},\text{items})$ equal to $(1,2),(2,4),(3,3),(4,2)$.
They compare both endpoints to the extrema within every observable group,
with and without fixed prevalence. They also solve full transportation
linear programs for continuous synthetic masses through eight classes, check
hidden-label and pairing invariance, and exercise 30,000 distinct answers.

```bash
uv run python -m pytest -q studies/escalation_audit/tests/test_bounds.py
```
