# Referee assessment · interpretation

**Keep the audit as a regression test. Stop short of flagship funding.** The replay demonstrates an exact blind spot in pairwise reporting. It leaves the operating decision unresolved. All differences below are per 1,000 valid splits unless specified. This review uses the locked design and aggregate results only.

## How much could a scheduler change?

A minus B yields +0.286 wrong unanimous decisions (95% interval −0.624 to +1.222). This excludes a material benefit for A at the declared margin but leaves material harm open. Neither majority correct mass nor conditional error resolves direction. Even optimizing one common pairwise-uniform lottery retrospectively gives a full range of only 0.687 wrong unanimities on this bank. That bound excludes task-specific schedules and has no sampling guarantee. The 4.31 percentage points of absolute YES movement on complete grids measure a different quantity. One noisy vote per cell can generate movement on its own. See [contrasts](../results/contrasts.csv), [schedule](../results/schedule.csv) and [movement](../results/movement.csv).

The exact-copy grids contribute +0.897 and the remainder −0.611. Matching a draft verdict need not imply imitation. Two adversarial reference flips suffice to reverse the pooled sign. These are sensitivity checks, with no estimate of actual mislabeling. See [strata](../results/strata.csv) and [label stress](../results/label_stress.csv).

## What can a cheap alert establish?

Log the ordered slot IDs. A uses one or three distinct slots, B always two. The cycles hold that count fixed but the singleton's direction identifies the cycle. These checks detect an implementation switch even with heterogeneous readers. Repeated text can occupy distinct slots, and the cycle contrast depends on the chosen order. Its interval also crosses zero.

A label-free drift alert cannot generally tell which switch is safer. For each split let h be the change in unanimity for the writer minority, u the change in total unanimity and s equal +1 if the writer majority is right and −1 otherwise. The change in wrong unanimity is

    E[u/2] + E[s (h − u/2)].

Monitoring average drift and writer accuracy separately loses their covariance. In [strata](../results/strata.csv), SciTail and RuleTaker both have above-chance writer majorities and positive minority drift (+5.45 and +20.04). To recover drift, sum the wrong-unanimity contribution on writer-right splits and coverage minus wrong unanimity on writer-wrong splits. The two tasks' wrong-unanimity estimates have opposite signs (−1.17 and +0.70), both uncertain. A [case-mix projection](../results/case_mix.csv) holding conditional responses fixed cannot establish that the direction will carry over.

## Is blinding worth buying?

Randomly withholding one draft reduces pooled errors versus B by 4.68 and **increases** coverage by 9.30. Yet the error estimates are +1.93 for Qwen and −6.53 for OLMo. OLMo supplies about 78% of weighted splits despite equal writer weights before triggering. The intervention changes evidence, retries and issuance. The gain cannot be attributed to eliminating assignment sensitivity. See [contrasts](../results/contrasts.csv), [exposure](../results/exposure.csv) and [costs](../results/costs.csv).

At the [assumed referral cost](../results/loss.csv) of 0.01, referring every split costs 10 error equivalents per 1,000 against 101 for random blinding with unanimous acceptance. Neither original nor blinded policy leads the unrestricted observed [loss envelope](../results/envelopes.csv). A restricted operator could value invariance, but the present results establish no reason to require these assignment margins in service.
