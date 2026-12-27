# Independent mathematical review · 27 December 2026 UTC

**Verdict.** The binary result holds. With failed votes, even equal issuance and equal unanimity coverage on every start do not recover the pooled reversal. A useful decision result is that the uniform two-reader control is the unique anonymous, vote-only rule preserving unanimity and requiring two supporting votes that completely removes this sensitivity on every ternary table. It changes how failures are treated.

I used the plan and supplied note, with no bank or investigator code. Independent local Python 3.12 enumeration counted outcomes directly on the 9 and 18 assignments of every grid. Exact rational elimination gave affine dimensions 8 for all pair-uniform laws, 1 with slot symmetry, and 1 with exactly two slots.

## Failure breaks the pooled reversal

Write C for correct, E for error and F for failure. For X in {C,E}, let M_X be issued majority mass, T_X unanimous mass, H_X the probability of exactly two X and one F, and K_X the sum of the three pair probabilities of two X. Write D for any failure, W = T_E, U = T_C + T_E, and Δ for A minus B. Counting agreeing pairs gives

    K_X = M_X + 2 T_X + H_X
    ΔM_C − 2 ΔW = ΔH_E − ΔD.

Pair matching fixes K_X. On complete grids D and both H vanish, so ΔU = 0 and ΔM_C = 2 ΔW. With failures the residual can be large.

**A tighter check when joint failures are rare.** Let R be the probability of at least two failures and no E. Let K_F be the sum of the three pair probabilities of two failures. Write a and f for the counts of correct votes and failures. The indicator combination M_C + U − 2W − R equals (a − 1)(1 − f) − f(f − 1)/2 before averaging. The right side uses only singles and pairs. Consequently

    ΔM_C + ΔU − 2 ΔW = ΔR,     |ΔR| ≤ K_F.

This was checked on all grids. The coefficient one is sharp on rows CCF, CCF, EEC. With at most one failure-capable reader on each start, the coverage-adjusted identity is exact after pooling.

| Sharp A minus B range over 19,683 grids | Minimum | Maximum |
|---|---:|---:|
| Issued majority mass for either verdict | −4/18 | 5/18 |
| Any failure or either unanimous verdict, separately | −2/18 | 2/18 |
| Unanimity coverage | −3/18 | 4/18 |
| ΔM_C − 2 ΔW | −5/18 | 7/18 |
| Conditional unanimous error, both rates defined | −1 | 1 |

On all 8,534 individual grids with both rates defined, ΔM_C times Δ(W/U) was nonnegative. **Do not pool this sign argument.** Give the following two grids equal mass. Each string is one reader's three votes. Counts are in eighteenths.

| Rows | M_C under A | M_C under B | W under A | W under B | U both | Issuance both |
|---|---:|---:|---:|---:|---:|---:|
| CEE, CEF, CFE | 2 | 4 | 0 | 2 | 2 | 8 |
| CEE, CEF, EFC | 6 | 2 | 2 | 1 | 2 | 8 |

Pooled, A raises correct majority mass from 6/36 to 8/36 and lowers unanimous risk from 3/4 to 1/2. Even the full failure-pattern distribution matches on each grid, since reader one always issues. The first row alone realizes a full unit of risk change at equal coverage. The matched-coverage error-mass change is bounded by 1/9 even after pooling. If U_A ≥ U_B, its absolute value is |T_CB ΔW − W_B ΔT_C|/U_A ≤ U_B/(9 U_A), where T_CB denotes correct unanimity under B. Swap arms otherwise.

## A rule that survives failures

Consider the probability h of issuing X from the three observed votes. Require two supporting votes and certain acceptance of XXX. For any tuple v, put v_i in slot zero of reader i and F elsewhere. A minus B for h is

    [h(v) − h(v₁,v₂,F) − h(v₁,F,v₃) − h(F,v₂,v₃)] / 9.

Thus universal invariance forces h to be a weighted sum of the three XX pair indicators. Its weights are nonnegative and sum to one. Conversely every such sum works. Verdict neutrality gives one common distribution over pairs. Reader anonymity forces uniform weights. This implements the rule with two calls, accepting XXY and XXF with probability 1/3 each, where Y is the opposite verdict. A strict three-issued requirement cannot work on all ternary tables. On binary grids alone, accepting a fraction p of split majorities gives Δh = (1 − 3p) ΔT_X, so 1/3 is unique.

**Sharp compromise.** Fix the acceptance rate q of XXF between 0 and 1/3. The smallest possible worst-case |Δh| over ternary tables is (1 − 3q)/9, attained exactly for q ≤ p ≤ 1/3. Three XFF rows force that lower bound. At p = q the change is (1 − 3q) ΔT_X. At p = 1/3 it is (q − 1/3) ΔH_X. Each specified output tuple moves by at most 1/9, so |ΔH_X| ≤ 1/3. Interpolate for intermediate p. Three XXY rows exclude p < q. Rows XYF, XYF, FXY exclude p > 1/3 since their changes in T_X, M_X and H_X are (−1,−4,6)/18. This bounds issued verdict mass, with no conditional-risk guarantee.

**Cost.** For error plus c per referral, before calls, each arm satisfies

    L_pair = (2 L_unanimous + L_majority + (1−c) H_E − c H_C) / 3.

On complete grids L_pair = (2 min L_unanimous + min L_majority + 2 |ΔW|)/3, taking each minimum over A and B. Their best arms are opposite when ΔW is nonzero. The pair rule therefore costs at least 2 |ΔW|/3 more than the best of those four options before saving one call. This is a benchmark against hindsight, with no claim that the better arm is known.

## Bounds for a single deployment policy

Slot permutation symmetry gives one cell weight a for all-equal triples, d for all-distinct, and b_i for singleton reader i. Equal-slot pair constraints give a + 2 b_i = 1/9 for each i. Distinct-slot pairs then give d = a. These are exactly mixtures of A and B, without reader symmetry. A common uniform relabeling of slots before each draw therefore makes A and B sharp endpoints for any fixed pair-uniform scheduler that sees only slot indices.

With exactly two distinct slots, let w(r,i,±) denote the weight for repeated slot r, singleton reader i and cyclic orientation ±. Equal-slot pairs give w(r,i,+) + w(r,i,−) = 1/9. Distinct-slot pairs give w(r,i,+) = w(r+1,j,+) for every j ≠ i, indices modulo three. Three such steps can reach any reader at the same r. This forces a mixture of the two cycles.

More generally, for each X, if every reader's X indicator varies, let z be the three exceptional slots and s the product of the three signs (+ for a lone X, − for two X). Expanding the indicators cancels every term of degree below three. For any pair-uniform law π and independent uniform I,

    T_X(π) = T_X(I) + s [π(z) − 1/27].

If a row indicator is constant the correction is zero. This applies to failures too. As 0 ≤ π(z) ≤ 1/9, any two such laws differ by at most 1/9 per output tuple. The same expansion works with a different target symbol per reader.

For a sharp range over **one common law**, accumulate the signed masses s by z over starts. Optimize the resulting linear expression over 27 nonnegative cell weights with each axis line summing to 1/9. The same works for loss by combining C and E. This respects reused starts and is tighter in general than optimizing every grid separately. Outcome-only pair frequencies omit the exceptional slots. If independent row permutations are genuinely unrestricted, independent draws minimize worst-case expected loss, since averaging any scheduler over those permutations gives the independent law. Shared six-slot records or known copy structure can rule out that ambiguity set.
