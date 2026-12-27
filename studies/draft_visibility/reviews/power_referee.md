# Independent review of the source-paired design

**Plan for estimation and a five-point effect.** Even the largest tier cannot reliably certify the proposed equivalence margins. This is an offline design check on invented outcomes. I independently simulated 200,000 banks per cell with seed 129772, collapsing the two writers to nine possible pairs of split count T and net correct change X per source. I kept format and control strata separate.

## What the budgets buy

The [planning law](../power.py) and stratified variance calculation agree with my check. Centrally, E[T] = 0.20 and P(both split) = 0.0292416. Conditional on both splitting, change correlation is 0.35. Thus Var(X − ΔT) averaged across formats is (0.15 − Δ²)(0.20 + 0.70 × 0.0292416). At zero, the split-effect variance is approximately 0.8267592/N. The per-screen standard error is one tenth as large.

**Initial v0.** At 120, 1,024 and 4,096 sources I get expected bills of $27.00, $142.92 and $571.23. The largest tier detected +5 percentage points (pp) 94.6% of the time using the original normal test. Requiring 20 changing sources each way blocked every directional claim at the smaller tiers in that simulation. If every change helps, this rule can never pass.

**Revised v1.** At the [assumed prices and central lengths](../design.py), cost in dollars is 0.1504 + 0.04512 per source + 0.39376 per split + 0.62464 extra per control split. The last two columns give probabilities of completing under budget and passing each respective product test.

| Ceiling | Sources | Mean splits | Mean / 95th percentile cost | 90% half-width at zero | Detect +5 pp when true | Exclude +5 pp at zero |
|---|---:|---:|---:|---:|---:|---:|
| $50 | 96 | 19.2 | $24 / $32 | 15.26 pp | Feasibility only | Feasibility only |
| $250 | 896 | 179.2 | $139 / $153 | 5.00 pp | 4.0% | 10.8% |
| $1,000 | 3,584 | 716.8 | $556 / $584 | 2.50 pp | 72.8% | 77.6% |

Doubling token lengths reduces completion to about 63%, 4.5% and 0.04%. At central lengths, strong writer dependence drops the last two probabilities for $1,000 to 40% and 43%. The simulation leaves variable billing, failures, labor, wrong-answer limits and mechanism power unresolved.

At zero, no central tier met both correct-yield margins in my draws. About 17,704 sources ($2,746) give 80% conditional equivalence power and 70,808 ($10,983) give 80% for both scales. The analytic targets omit sparse-event gates. At 4% discordance and 15% mean split rate the nominal 3,272-source conditional target actually gives about 11% gated power.

## Calibration

Use Y = X, −X or 0.05T − X. Under ΣE[Y] ≤ 0, source independence and the arithmetic–geometric mean inequality give E[Π(1 + 0.25Y)] ≤ 1. Factors are positive. Markov's inequality validates thresholds 40, 40 and 20 respectively for a fixed bank. Rejection for harm implies rejection of a five-point gain on that same bank. A cost stop can withhold rejection. The guarantee is unconditional and does not cover selecting a favorable prefix.

At 3,584 sources, a true five-point gain was falsely excluded 0.68% of the time centrally and 0.10% at 50% discordance. A fixed 0.25 is near optimal for expected log growth at the central target. At 50% discordance the two power figures fall to 7.1% and 9.3%. Both expected log products are then negative under their respective alternatives, so power approaches zero as enrollment increases.

## What two repeats identify

Under stable, independent binary calls conditional on a fixed assignment, mean cross-arm disagreement minus mean within-arm disagreement estimates H = E[d²], with d = pD − pC. For G = E[max(d,0)] and L = E[max(−d,0)], H ≤ G + L ≤ √H and G − L = Δ give the proposed bounds. Joint evidence for H > |Δ| establishes both signs. With pC = .5, equiprobable pD of .6 or .8 gives the same [four-call law](../tests/test_power_referee.py) as .45 or .74 with weights 4/29 and 25/29. Only the latter has harms.

A further check uses independent paired changes F₁ and F₂ on each split. E[F₂ 1{F₁ = 1}] = E[d pD(1 − pC)] ≤ G. Reversing both signs gives a lower bound on L. These two quantities sum to H and can sometimes establish both signs even when H ≤ |Δ|. Average over all pairings and divide by all splits.

Independent redraws with replacement target squared changes after averaging over assignments. On the same control splits, fixed repeats target H before averaging. Their expected difference is the mean assignment variance of pD. Preserve negative estimates and resample whole sources.

## Replay

Run the [standalone recount](recount_power.py) from the repository root with Python 3.12 (checked on 3.12.2) and NumPy 2.5.5. I used one CPU process and limited numerical libraries to one thread. No project data or other packages are needed.

```sh
env OPENBLAS_NUM_THREADS=1 BLIS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  python -B studies/draft_visibility/reviews/recount_power.py
```

The script prints one JSON record per cell. Each of the three simulation passes restarts seed 129772. Look for `v0`, `v1_product` and `v1_equivalence`. The `growth` records use exact scenario probabilities. The pilot cannot meet the 100-source equivalence rule, so the v1 equivalence pass skips it.
