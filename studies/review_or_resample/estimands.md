# Review or resample · decision and precision plan

[Runbook](reference/RUNBOOK.md) · [Estimator](analysis.py) · [Blind design calculation](precision.py) · [Independent enumeration](recount.py) · [Costs](costs.md) · [Tests](tests/test_analysis.py)

## One primary decision

The prediction is positive mean **correct decisions per input** for split-triggered review relative to buying the three remaining writer draws. No minimum effect is predicted. An incorrect answer and a deferral both contribute zero to this endpoint. Correctness means agreement with the released reference. Report incorrect and deferred probabilities, coverage and accuracy among issued answers alongside it. The conditional accuracy is aggregate correct mass divided by aggregate issued mass. An arm can improve correct yield while making more errors.

Let $C_{icw}(p)$ be the expected correct mass of policy $p$ for source $i$, corpus $c$ and writer $w$. On the five published corpora the primary effect in percentage points is

$$
100 \cdot \frac{1}{5}\sum_c \frac{1}{n_c}\sum_i
\frac{1}{2}\sum_w \{C_{icw}(\mathrm{review})-C_{icw}(\mathrm{sample6})\}.
$$

Use all assigned inputs, the natural verdict channel, the original panel and all 20 starts. The writer pair is Qwen and OLMo. The five corpora are TabFact, BoolQ, SEM-TAB-FACTS, SciTail and RuleTaker. A missing corpus withholds the five-task estimate. Stints stays separate, averaging the three worlds within each source for these policy estimates. Its frozen-advice intervention has its own [family-stratified analysis](stint_analysis.py).

A positive lower two-sided 95% percentile endpoint supports average improvement on this fixed suite. Require positive lower endpoints for both individual writer means before describing cross-writer replication. No individual task or additional comparator is promoted to a confirmatory claim. Report each task and writer, both writer means, the original Qwen task pair, the three added tasks and the suite with each corpus omitted in turn. Label individual task claims exploratory and give their intervals. Task and secondary intervals are pointwise. These comparisons say little about new domains or model families beyond those chosen.

For secondary noninferiority compare review against always distributing. A two-sided 95% correct-yield interval wholly above −0.5 pp supports the stated margin. One wholly below −0.5 pp indicates a larger loss. Otherwise the margin is unresolved. Show the same comparison on matched complete grids alongside its all-input version, including errors and deferrals. Apply strict inequalities with tolerance $10^{-10}$ in proportions. A degenerate resampling interval needs the accompanying sparse-event caveat.

## Decisions on one recorded bank

A start contains three distinct slots drawn uniformly without replacement from six. Duplicate outputs retain all their slots. If a required vote is unavailable the assignment defers even when two observed votes agree. An invalid start defers in every split-triggered policy. A valid unanimous start stops with the writer verdict. A valid split invokes the following branch.

| Key | Action on a split |
|---|---|
| `review` | Average all six one-to-one assignments of the three drafts to Llama, Gemma and Mistral. A failed assignment retains its one-sixth weight. |
| `sample6` | Buy all three unused writer draws. Take a majority of six. A valid tie gives half correct and half incorrect mass. |
| `sample5` | Buy two unused draws, averaging the three pairs, then take a majority of five. |
| `stop5` | Buy a fourth draw. Take a fifth only after a valid 2–2 tie. Stop at the first required failure. Average the six orders of unused slots. |
| `fresh_panel` | Take the majority of the three unaided readers. |
| `one_expert`, `fresh_llama`, `fresh_gemma`, `fresh_mistral` | Take one unaided Phi, Llama, Gemma or Mistral verdict. |
| `writer3` | Keep the original writer majority. |

For a complete six-draw bank, the three sampling rules have equal expected accuracy averaged over all starts. A 3–3 tie balances over orders. Otherwise every five-draw subset has the same majority. Their costs can differ. The direct replication, `first3`, fixes slots 1–3 and still averages over unused-slot order. A 3–3 tie then awards 1/2 to each answer under six votes, while the original majority wins with probability 2/3 under five. Failures can also separate the policies.

Standalone controls include a uniformly chosen writer draw (`writer1`), each fixed slot (`slot1` through `slot6`), each unaided reader (`llama_alone`, `gemma_alone`, `mistral_alone`, `expert_alone`) and their base three-reader majority (`panel_alone`). The random draw is uniform within the starting triple and hence uniform over six slots in the all-start analysis.

**Matched random routing.** Let $V$ indicate a valid start and $T$ a valid split. Fit $r=\sum T/\sum V$ separately by corpus, writer, format and analysis subset, setting it to zero when there are no valid starts. Refit inside each resample before averaging writers and corpora. The random policy is the exact mixture $(1-r)W+rR$ of writer majority $W$ and always distributing $R$. Both branches require all three starting votes. Equal nominal volume does not imply equal tokens, retries, latency or price. The rate is a retrospective comparator.

**Placement.** Always distributing (`always_review`) reviews every valid start. Sharing (`always_shared`) selects one uniform draft and requires only that draft and its three reviews, as in [the supplied scorer](reference/six_draw.py). `shared_valid` requires all three writer slots before sharing. Independently drawing one of the three slots for each reader with replacement (`iid`) averages 27 choices. `iid_valid` also requires a valid start. Each reader has the same draft marginal on a complete grid under all three placements.

## What the comparisons identify

**Assignment.** Compute distributed minus shared expected correct mass. For a complete 3 × 3 grid let $P$ count correct majorities in the six permutations and $C$ count correct majorities in the three shared columns. The difference is $(P-2C)/6$. In `first3` this reproduces the original assignment contrast on complete grids. For all 20 starts report both the average on complete six-draft banks and a separate ratio over all complete 3 × 3 starts. Operational versions use every input, with both the one-draft and valid-start sharing rules. The valid-only ratio conditions on the writer start alone.

On complete banks report the fraction of starts helped, hurt or changed, mean absolute movement, the fraction with two or more moving readers, reader contradiction of assigned verdicts and the copying benchmark. If each reader copies, distribution reproduces writer majority while sharing reproduces a random draw. Subtract that benchmark from the assignment contrast. Separate review gains on split starts with zero and nonzero assignment effects. This partition uses observed reviews and cannot select inputs in advance.

**Transitions.** On split and unanimous starts separately, count writer errors rescued, correct judgments spoiled and each form of lost coverage. On splits also compare review with six votes, including decisions issued by review after sampling deferred. Divide these masses both by all inputs and by the corresponding stratum. An independent fair coin partitions six-vote ties. The net comparison on splits equals rescues minus spoils plus deferred-to-correct minus correct-to-deferred. A favorable matched-random result alone could reflect choosing where review does less harm.

**Complementary trigger.** Restrict to six valid writer votes. Keep the original triple as both the decision and the reviewer input. Let $T'$ be disagreement in the complement. Replace $T$ by $T'$ only for routing. Averaging all 20 starting triples makes the rates identical per bank. The own-minus-other correct-mass effect separates as

$$
E[(T-T')R] - E[(T-T')W].
$$

Report both signed terms, the change in errors and deferrals, the switch probability and the same results on complete grids. For 0 through 6 correct writer draws, switch probabilities are 0, 1, 0.4, 0, 0.4, 1 and 0. The writer term is −0.2 for two correct draws, +0.2 for four, and zero otherwise. It equals the all-start six-vote policy's correct mass minus writer majority on these banks. Review can benefit from selecting unusually poor writer draws. This decomposition does not isolate a causal change in reviewer competence. The complement needs extra samples. In `first3` the two trigger rates can differ, so only the all-start contrast provides the equal-rate diagnostic.

## Missing replies and panel changes

A natural complete grid requires the three readers on all relevant drafts, including the drafts themselves. This is 3 × 6 in `all20` and 3 × 3 in `first3`. The stricter `fully_observed` subset adds all six writer votes, three unaided panel votes and unaided Phi. Missingness can change which cases remain. Show their exposure and the all-input result together.

The paired recovery modes change only exhausted reader failures, including unaided failures. A missing writer suppresses every dependent review in both formats. Keep every naturally valid verdict. Report absolute outcomes, recovered minus natural outcomes, changes in each policy contrast and agreement among newly issued decisions. Recovery evaluates a constrained follow-up with the frozen response in context. It cannot identify what would have happened under a different initial decoding rule.

On the prespecified fourth-reader subsample, compare `base` with `replace_llama`, `replace_gemma` and `replace_mistral`. Phi takes the omitted reader's position in advised and unaided votes. All four panels receive the same groups and writer slots. Report all-start outcomes by panel, paired changes from the restricted base and paired recovery results. Selection of the best observed panel is outside this analysis.

**Failure bounds.** Keep the original validity and trigger for each start. Report limits separately from the operational score and from sampling uncertainty.

- For review versus sample six, complete failed reviews on existing drafts and failed additional writer draws with binary votes. The lower endpoint makes every missing review wrong and every missing extra draw right. Reverse those assignments for the upper endpoint. Majority and fair tie scores are monotone in each vote, so the limits are attainable with consistent fills across starts. Invalid starts still defer. Use the same argument for the fixed-five and early-stop policies, which agree on every completed split order. Unaided and writer-majority comparisons use the analogous binary limits. For always distributing, all split branches cancel exactly, leaving the negative review effect on unanimities.
- For the random comparator combine the writer and always-distribute limits at the refitted rate. A failed cell can enter both terms with opposite signs, making this an outer bound. For one-draft, fixed-slot, shared and independent-slot alternatives allow unanswered comparator decisions any correct mass between zero and their deferred mass. These conservative limits need not be jointly attainable with the review completions.
- `sample6_unanswered` additionally allows any correct mass on unanswered split assignments in either arm, with common stops and invalid starts held fixed. The binary-completion range can exclude the operational score when two valid votes already force a majority under every completion.
- For distributed minus shared, optimize over **joint** binary fills of failed cells. Enumerate the two readers with fewest missing constructible votes. Given their votes $a,b$, majority correctness with the remaining vote $x$ is $ab+\mathbf{1}[a\ne b]x$. Sum the coefficient of each free $x$ across all assignments before choosing its extremum. The two operational ranges hold unavailable writer slots fixed. The separate `all_cells` range hypothetically fills even unissued reviews, matching the earlier assignment sensitivity. It assumes responses on drafts that may never have existed.

## Sampling, precision and reporting

Use 10,000 paired percentile resamples, NumPy default generator seed 730109, sorted corpus then sorted group order and 250-draw multinomial blocks. Resample whole sources within corpus. Keep both writers, sibling worlds, proposals, failures, assignments, alternate panels and formats together. The fourth-reader and matched-grid subsets inherit these same multiplicities. Weight writers and tasks equally in the target population. For conditional results divide the weighted numerator by the weighted eligible mass. Refit the random comparator inside each corpus and writer before pooling. Conditioning can thus change the mix of writers and corpora. The selected panel is compared on its own groups within each corpus.

For extra source links, form transitive components before restricting to the retained roster. Reject any component touching two retained corpora. Repeat the policy analysis with the same seed, resampling whole components and weighting their contributions by original source count, including the variable denominator. The point target stays fixed. When links do not merge retained groups the original intervals apply. With only one component or a constant empirical contrast, a zero-width interval says little about future sources.

Use linear 2.5th and 97.5th percentiles. A zero conditional denominator gives a missing estimate. Withhold interval endpoints when any resample is undefined and report how many were missing. The rate-matching convention of zero for an empty valid set is specific to that policy. The reported rates include both the mean of stratum-specific rates (`conditional_rate`) and the pooled ratio among valid starts (`valid_weighted_rate`).

Report numbers of sources with any split, writer-inputs, valid starts, split starts, split assignments, deferred split assignments and complete grids. In the paired-writer row count a source once if either writer ever splits. Twenty starts and 120 permutations still supply one bank. Include positive, negative and zero source counts, paired source second moments, bootstrap standard errors, realized half-widths and the illustrative normal-design difference $2.802\,\mathrm{SE}$. Under independent exchangeable sources the one-sided 95% exact binomial upper probability of any change bounds how often a change occurs. The negative of the 97.5% upper probability of any net loss is a conservative harm-only sensitivity, allowing the full unit loss on each such source. Neither replaces the paired intervals.

### Blind design illustration

Before evaluation use `precision.project(sizes, triggers)`. Supply planned counts of groups by corpus and a seven-bin histogram of 0 through 6 YES votes per writer on **complete, disjoint technical fixtures**. Counts or proportions are accepted. No reference, reader judgment or signed outcome enters. The fixture histogram is applied to every published corpus. The projected population excludes Stints and assumes complete banks. This restricts the calculation to a design illustration. Do not use it to resize or select cases.

With $k$ YES votes the fraction of starts that split is $t_k=1-[\binom{k}{3}+\binom{6-k}{3}]/20$. The first-three simulation uses a single Bernoulli trigger with that marginal rate. For the all-start simulation use $t_k$ itself. Multiply that weight by a common shock across disputed starts within each source and writer. The shock is ±1 with probability $v/2$ each and zero otherwise. Use $v=0.10, 0.35, 1.00$ to span low, illustrative and maximal conditional second moments. These are hypothetical outcomes. Perfect within-bank dependence avoids crediting the permutations as independent observations.

For each setting simulate 10,000 null suite means with seed 730109 under independent writers and under a common shock with aligned trigger ranks. Report the central 95% of simulated null means, simulated standard deviation and analytic standard error. For source second moment $s$ with zero mean and $K$ tasks the latter is $\sqrt{s\sum_c 1/n_c}/K$. Include invented sparse and maximal split cases with mean trigger weights 0.10 and 0.90. The normal approximation at 80% power and two-sided 5% needs $\lceil(1.960+0.842)^2\,0.35/0.05^2\rceil=1{,}099$ independent disputes for a five-point conditional gain, using unrounded quantiles. Correlated starts cannot count toward that number individually. Simulation and realized precision are descriptive and offer no power guarantee.

## Aggregate interface

Only after the joint prediction and manifest checks, locally join the locked IDs with their references. Pass both writers per item to `analysis.run(rows, links=None, reps=10000, seed=730109)`. Use the [reference row](reference/RUNBOOK.md) plus `fourth`, `recovered`, `blind_recovered`, `solo_recovered` and `fourth_recovered` in the [declared shapes](costs.md). The four recovery fields hold the final paired votes, including all preserved natural successes. Both fourth-reader fields must be null on unselected groups. Reference-only synthetic checks are flagged with `extended_schema=false`. A production run must have `extended_schema=true`. The standalone scorer cannot detect a missing whole group. Independently run `recount.audit(rows, production, roster=roster, links=links)` against the complete locked input manifest.

Use `by_task.tabfact.writers.qwen.all20` for an individual result or `suites.five_task.equal_writers.all20` for the primary population. Replace the mode with `first3`, `recovered` or `first3_recovered` for paired controls. Panel estimates live under `panels` and `panels_recovered`. Each policy or contrast metric is an array of estimate, lower and upper percent or percentage points. Counts, second moments and nominal calls retain their natural units. The principal contrast is `review_minus.sample6.correct`. Use `policies` for absolute outcomes, `rates` for exposure, `complement` for the valid-six decomposition, `complement_complete` for the matched subset, `transitions` for outcome changes and `bounds` for fill sensitivities. The `undefined_replicates` map lists affected paths only. Keep joined rows private.
