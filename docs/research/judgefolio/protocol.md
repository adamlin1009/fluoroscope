# How much supervision makes a vote worth buying?

**External screen for the public binary JudgeFolio release, 26 December 2026 UTC.** This document fixes the hypotheses, analysis and stopping decision before retrieving test ballots. The investigator specified the question, target, budget, comparison set and continuation threshold. Lead Codex implemented the design, read prior studies and the upstream code, and completed a [training-only rehearsal](training/README.md). [Roundtable objections](review.md) and [earlier exploratory data](archive/README.md) informed secondary predictions. This Git record is a time-ordered commitment, not registration with an independent authority.

## Scope and estimands

A user can pay to label cases once and can pay for other judgments on every later case. Our question is whether more of the first resource makes the second more useful. For task $t$, split $r$ and target-label budget $k$, score each policy on exactly the same assessment items. All scores are reference agreement. The primary unit for summaries is a **source**, not a ballot.

- $V_{trk}$ is the accuracy of the learned weighted vote. It uses the JudgeFolio posterior skill vector and covariance to weight 30 judges.
- $S_{trk}$ is the accuracy of the single member with the highest component of **that same posterior skill vector**. It uses the identical transfer history, screening votes and audited labels.
- $H_{tr}=\max_{j\le30} A_{trj}$ is the highest empirical assessment accuracy of a fixed individual among all 30. Choose again on each task and split. It cannot depend on the item within a split. It is independent of $k$.

Compute $V-S=(V-H)+(H-S)$ within split. Average the 20 splits within task, tasks within source, then sources equally. Apply the same hierarchy to differences and resampled estimates. Each of the 12 test tasks has its own source. Do not maximize after averaging. A source with 35 clusters gets the same weight as one with 950.

**One primary contrast.** Mean $V-H$ at **100** audited items per pilot. A positive value beats the empirical ceiling of any choice of one fixed member per task and split on average, including random mixtures of fixed members. It need not beat each individual on every source. The ceiling does not apply to item-dependent routing, member recalibration, access to external evidence or a different roster. H is optimistic for expected agreement on new data. Neither $H-S$ nor the failure of a vote to beat H identifies the population gain achievable through selection.

**Practical contrast.** At the same budget, is $V-S$ positive, by how much and for how many more requests? Translate the difference into net agreements per 1,000 equally source-weighted decisions. If positive, report extra nominal calls per net extra agreement as $29/(V-S)$ with the difference in fractions. This ratio is unstable near zero. It is an exchange rate in requests under the recorded policies, not a monetary return or the outcome of individual causal interventions.

## Predictions exposed to possible failure

| Question | Prediction before access | What would count against it |
| --- | --- | --- |
| Can a learned vote clear a meaningful individual ceiling? | The scientific alternative is a mean gain above 1 pp with the safeguards below. After rehearsal, our forecast is that it will **miss** this demanding screen. | Passing all gates overturns our forecast and warrants prospective validation. A miss closes this protocol regardless of attractive secondary results. |
| Does the vote help a user who must select in advance? | We expect positive V − S at 100, even if V − H is nonpositive. | A zero or negative mean V − S defeats that practical prediction. Report any source concentration and sensitivity to missing votes. |
| Does extra supervision narrow the scientific deficit? | From 25 to 100 labels, V − H will increase. The earlier five-member sign crossover is **not** a prediction. | A flat or negative change. Since H is fixed across budgets, this change equals the change in V. |
| Does the cheaper alternative learn as fast? | From zero to 100 target labels S will gain more than V, shrinking V − S. Report 25 to 100 separately to isolate the change after the first audit. | A nonnegative change in V − S over the first contrast, or a gain fully matched by equal voting without supervision, weakens the proposed interpretation. |
| Do history and regularization matter? | The vote's lead over its no-history variant will be larger at 25 than at full pilot. We expect ridge improvement from 25 to 100 even if the per-label penalty is held fixed. | An equal or reversed history contrast, or a ridge improvement seen only when the relative penalty decays. |

The continuation decision is the only prespecified primary claim. The other comparisons are diagnostic, with paired differences and ranges. No search for a minimum budget, fitting a crossing curve, multiple testing for positive subgroups, changing the vote or claiming a subgroup as a successful primary result.

## Inputs and deviations from JudgeFolio

Use the [authors’ immutable release](https://github.com/Chao1208/judgefolio/tree/fdb7ff612f6277b8deb1debf3f6813df268a8d99) and [Git blob manifest](release.json). Read only the 75 released binary training tasks from 56 sources and the 12 released binary test tasks. Keep all Judge01–Judge30 columns and the majority reference. Drop only rows without a majority reference. The [test inventory](../judge-selection/inventory.csv) has 10,661 labeled items, 5,957 clusters and ten task families. No free-text answers, participant identities, model names, prices or safety outcomes are inferred. The [upstream source notes](https://github.com/Chao1208/judgefolio/blob/fdb7ff612f6277b8deb1debf3f6813df268a8d99/data/sources.csv) describe reference construction. Agreement can mean matching an annotation or preference. It does not imply truth.

The original prior needs 197 training tasks and some unavailable references. The release withholds 23 reference sets across both partitions. We restrict the transfer statistics to the public **binary** training pool, forgoing released multiclass history as well. Use the released human-majority constants $b=0.1661269062193232$, $\kappa_0=68.41322740707284$, $\nu=574.6822402566629$. They were calibrated by the authors on their full training set, including sources used for rehearsal. They are a fixed indirect source of historical information. No recalibration, label recovery for withheld tasks, borrowing from test tasks or access to expert labels for fitting.

For each target remove the entire same source unit, the target itself and every name in the upstream exclusion list. See [seeds and exclusions](seeds.csv). Retain the authors’ task weighting within priors. Use their residual skill direction shrunk toward the global direction, the median skill level and dispersion, and the mean off-diagonal correlation. When no family match remains, use all eligible training tasks for the global fallback. A single eligible family task is retained with the prescribed shrinkage. Record the actual pool of task names. Preserve the 30 consistent anonymous IDs. The special correctness exceptions concern nonbinary tasks outside this study.

Use the original routines for data, prior statistics, entropy, sampling, posterior, covariance and long-only portfolio optimization. We calculate binary weighted agreement, not the paper's primary portfolio metric. Supply the released binary reference directly even when all votes are missing. For nonempty ballots check equivalence to the upstream reconstructed reference. This is a **public adaptation** of JudgeFolio on reused data. It is neither a re-estimation of the authors’ full prior nor independent sampling of models.

## Splits, labels and comparators

Use the exact author seeds, original file order, integer cluster IDs and 20 permutations. In each split put the first floor-half of shuffled clusters in assessment. Order remaining items by decreasing base-two Shannon entropy of valid votes, with zero entropy for an empty row and stable file order for ties. Consume the upstream random pool permutation after each split even when unused. The first 25, 50, 100 and all items form nested audits. Add 0 as a diagnostic for historical information alone. Full varies by split and source. Budget labels are items, not distinct clusters. No pilot labels come from assessment clusters in the same split. A cluster may play different roles in different splits.

| Rule | Fitting and decisions |
| --- | --- |
| Equal majority | All 30 have equal weight without labels. |
| Empirical single | Use the highest audit accuracy among valid responses, ranking a member without a valid vote last. Undefined at zero labels. |
| Posterior single S | Choose the largest unrounded posterior mean excess return from the JudgeFolio fit. |
| JudgeFolio V | Use the published posterior and shrinkage covariance followed by the released nonnegative tangency solver. Preserve the published equal-weight fallback for all nonpositive means or solver failure. Report fallback counts. |
| JudgeFolio without prior | Use the audit means and Ledoit–Wolf covariance alone. At zero labels return equal weights. This changes both mean and covariance treatment. |
| Signed ridge | Encode votes ±1 and invalid votes 0, reference ±1. Minimize summed squared error without intercept plus $\lambda\lVert w\rVert^2$, allowing negative weights. Use $\lambda=1$ and a matched control $\lambda=k/100$ so the latter has constant penalty per label and both agree at 100. Use every audited row. Preserve unanimous valid answers. A signed margin within $10^{-8}$ of zero falls back to ordinary majority. Undefined at zero labels. |
| Hindsight H | Score every fixed individual on the assessment set with missing votes wrong. Maximize only after scoring. A tie in the maximal accuracy cannot affect H. Use the earliest ID for item accounting when tied. |

Use the smallest upstream random tie key for empirical and posterior singles. Generate keys for every split and the authors’ entire budget grid (0 through 10, then 15, 20, 25, 30, 50, 100, 200, full). Use the same key vector at a given position even in resamples. Where multiple keys tie, the first ID wins. For nonnegative votes ignore invalid responses, split binary ties within absolute mass $10^{-12}$ equally, and score zero if no positive-weight valid vote remains. A missing single always scores zero on the same denominator. No unrequested tie resampling.

If any target lacks the registered roster, references, a valid prior, all 20 eligible splits (at least 50 assessment items each) or a full 100-item pilot in any split, mark the planned screen infeasible. Report the fault. Never reduce the denominator or change the audit. An undefined primary quantity or complete-case guard blocks a pass. No extrapolation to the 200-item upstream slot.

## Paired resampling

Keep histories, task roster, split memberships and within-cluster items fixed. For each task with $C$ clusters, sample $C$ cluster IDs with replacement, implemented by a uniform multinomial count vector in sorted cluster order. **One multiplicity per cluster per replicate** applies to all judges, methods, budgets and all 20 appearances, including when a cluster switches sides. Items within a split are weighted equally before cluster multiplicity. Divide by the resulting number of assessment items on that split. Never pool individual rows across splits. Draw independently across tasks. Combine the same replicate index across sources. Do not resample the 12 sources or the 30 judges.

- **Primary sensitivity.** In 2,000 joint draws, repeat pilot items by their cluster counts in the original entropy order, then take exactly the first 100 slots. Identical copies may fill multiple slots. Refit V and S on that prefix and score both on the resampled assessment side. Recompute all 30 scores and H in every split and draw. Also retain the score of the original assessment winner in each draw. Use NumPy's default generator seeded with the pair (610218, author split seed).
- **Fixed-fit sensitivity.** In 5,000 draws with seed pair (610217, author split seed), hold every fitted policy fixed and resample assessment clusters jointly across budgets. Recompute H. Report changes from 0, 25 and 50 to 100 and from 25 and 100 to full. Undefined zero-label controls remain blank. Training rehearsal counts were 120 joint and 500 fixed draws per task.
- Infeasible draws are discarded **for that entire task replicate**, with no label-based filtering. Redraw if any assessment is empty or any joint pilot has fewer than 100 slots. Record rejections. Halt if 100 batching attempts do not suffice. Report the mean number of distinct audit items in joint draws.
- Report point estimates, SD, shift of the resampled mean from the observation, and linearly interpolated 2.5th and 97.5th percentiles. These are **sensitivity ranges for these sources**, without a coverage claim. Maximizing noisy, tied and correlated performances can shift the distribution, and refits can duplicate the most disputed cases. Show the incremental gain to H from reselecting rather than holding the observed winner. [Training simulations](training/README.md) estimate the scale of the effect without adjusting H.

## Diagnostic comparisons and cost

At 100, preserve fitted rules and restrict assessment to rows where all 30 voted, recomputing H. Separately award half credit to missing individual decisions and to an empty weighted decision. Fit the same methods with the first 100 of the upstream random permutation as a sensitivity to the disagreement screen. These comparisons never alter the nominal entropy sample or roster.

Report gains and losses against the H winner item by item, a per-task best individual after averaging its performance over splits, and the performance of a single selected by all pilot labels counting invalid responses as wrong. The disjoint pilot winner uses privileged additional labels at smaller budgets. Its gap to H contains selection regret and maximization bias. It is not a correction. Show every source and all 12 equal-weight leave-one-source-out means. Source and budget variation is descriptive. Task content, sampling and composition are confounded.

Charge one attempted vote per judge, even for an invalid reply. The supervised policies share **30 times pilot size** screening calls, reusing those predictions on audited items. Count audit labels separately. Equal voting, a history-only rule and a zero-label single need no target screen. Count 30 attempted deployment calls for every panel and one for every selected single. Do not prune weights, use early stopping, price H as deployable, or translate requests into financial cost. The transfer history is an already available shared resource. None of these is a measurement of latency, user time or billed inference.

## Decision and verification

Proceed to propose a prospective evaluation **only if all four checks pass**, using unrounded values.

1. Mean V − H at 100 is **strictly greater than 0.010** in agreement fractions.
2. Its primary joint-resampling 2.5th percentile is **strictly positive**.
3. Every leave-one-source-out primary mean is **strictly positive**.
4. The all-30-valid assessment contrast remains **strictly positive**.

No rescue by a different budget, regularizer, family, task subset, voting rule or bias correction. A pass would support A, complementarity on the registered cases in aggregate, and motivate a proposal using named models, individually adjudicated references and measured costs. If V − S is positive but V − H is nonpositive, B is a possible accounting explanation because H − S covers the observed advantage. It cannot prove that a realizable selector would close the gap. Opposite signs by source or budget can suggest C descriptively. They do not identify causes or effects of changing the roster. Use D when the data cannot discriminate, especially for population claims. A failed screen closes the protocol. Assess its value without concluding impossibility.

The [second implementation](../../../src/fluoroscope/judgefolio/recount.py) reads the raw files, reconstructs transfer history and audit order, checks the released weights' decisions, fits the portfolio via Cholesky and nonnegative least squares and rechecks the joint draws. Report numerical differences. The published optimizer defines V. Do not choose whichever implementation scores better. The [export check](../../../src/fluoroscope/judgefolio/audit.py) independently weights source contributions and recomputes the decision. A discrepancy in raw scores beyond numerical tolerance must be investigated and documented before interpretation.

The [driver](../../../scripts/judgefolio.sh) checks hashes of the frozen inputs before test retrieval. Run it once for the external evaluation, retain every file and record any interruption or implementation error. A technical recovery must preserve the registered policy, data, random streams and earlier artifacts. No new paid generation, model training, deployment or paper drafting.
