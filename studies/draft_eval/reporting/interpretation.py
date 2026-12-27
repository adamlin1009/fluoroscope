"""Interpretation of the single released evaluation. See results, report/tables and review.md."""

NOTES = {
    "abstract": (
        "Three AI readers checked drafts from one writer model. We compared sharing one draft with assigning three separately sampled drafts, including duplicates. Regrouping the same nine judgments held each reader’s expected accuracy fixed on each complete question. Majority agreement changed by +0.14 percentage points on TabFact and -0.03 on BoolQ. Both intervals exclude a one-point gain. Independent bare recommendations with a 25% error rate hurt both tasks. A prospective secondary rule reviewed only disputes. It improved on writer majority on TabFact. Against always reviewing, replay estimated 45-49% fewer calls and more correct decisions per input on both tasks. Avoiding deferrals drove the advantage. Wrong answers did not reliably decrease."
    ),
    "lead": (
        "Test whether a review fixes more mistakes than it introduces. Changing which reviews appear together had little effect here. If three drafts already exist, TabFact supports spending review calls on disputes. On BoolQ, one unaided Gemma call achieved the highest observed yield."
    ),
    "primary": (
        "We predicted a gain of at least one point on TabFact and a positive direction on BoolQ. The interval excludes the predicted TabFact gain. BoolQ’s direction remains unresolved. On both tasks the entire 95% interval lies inside the prespecified band of plus or minus one point. This constrains the size of the average effect under source resampling. It leaves small gains and losses possible."
    ),
    "sparsity": (
        "On TabFact 67 questions favored distribution and 58 favored sharing. BoolQ had only 13 gains and 14 losses. Even changing every BoolQ sign in favor of distribution could buy at most 0.69 points here. Both tasks exceeded 20 changed groups. With actual complete counts and the pilot’s upper second moments, the nominal detectable differences against zero were 0.99 and 0.84 points."
    ),
    "missing": (
        "Across all binary fills of missing cells, the finite-roster difference ranges from +0.020 to +0.275 pp on TabFact and -0.194 to +0.014 on BoolQ. These bounds vary the missing votes on the observed inputs. They do not include sampling uncertainty. Restricting to unmodified calls selects on model behavior."
    ),
    "why": (
        "The policies differed on 7.59% of complete tables and 2.33% of passages. Of the 5.26 point gap, 3.26 points track how often each task produced identical texts, varied texts with the same verdict, or disputes. The other 2.00 track differences within those categories. Among disputes alone, the policies differed on 103/156 tables and 12/33 passages. Task, prompt and source all vary."
    ),
    "stable": (
        "On TabFact the 56 grids where only Llama stayed fixed contributed +0.324 pp. The other two possible stable readers contributed -0.223 pp together. All three switched on 45 grids, adding +0.040 pp. On BoolQ at most one reader moved on 1,127 of 1,157 grids, forcing a zero effect there."
    ),
    "copy": (
        "Perfect copying turns sharing into one writer draw and distribution into writer majority. In fact readers contradicted 13.82% and 7.85% of assigned verdicts. Subtracting the copying prediction from the routing effect leaves +0.30 pp [-0.31, +0.92] and +0.06 [-0.36, +0.45]. We cannot distinguish those residuals from zero. Corrections can still occur under both assignments."
    ),
    "advice": (
        "Independent advice lowered agreement on both tasks. A reader that followed the recommendation and one that reversed it always canceled under sharing. Their stable colleague was correct on 135/189 such tables and 25/32 passages. Independence broke the tie on some assignments, costing 0.951 and 0.301 points across all complete groups. The direction depends on the accuracy of the reader losing control."
    ),
    "disputes": (
        "Review added 9.90 correct decisions per 100 disputed TabFact inputs [2.93, 17.12]. On BoolQ it added 15.24 [-1.43, 32.20] across just 35 disputes. Among unanimous triples it fixed 17.65 and 19.17 errors per 1,000 total inputs, while overturning 18.43 and 15.28 correct answers. Disagreement misses real opportunities."
    ),
    "adaptive": (
        "Compared with writer majority, adaptive review added 9.61 correct decisions per 1,000 tables and an uncertain 4.44 per 1,000 passages. Both prespecified lower endpoints against matched random were positive. On BoolQ the limit was just +0.009 pp and sensitive to simulation noise."
    ),
    "margin": (
        "The lower limits against always distributing clear the prespecified -0.5 pp margin for correct decisions per input on both tasks. A conservative check that counts every possible loss and ignores gains gives lower bounds of -3.19 and -3.55 pp. This one-sided check alone cannot rule out a consequential deficit."
    ),
    "coverage": (
        "Always reviewing lost 10.39 and 20.00 correct unanimous answers per 1,000 inputs to deferral. Among answered inputs, adaptive accuracy differed by +0.12 pp [-0.71, +0.99] and -0.31 [-1.31, +0.71]. Neither interval establishes a gain in accuracy when an answer is delivered."
    ),
    "conclusion": (
        "Before buying multiple opinions, measure two things separately. How often can regrouping the same reviews move the decision? On which inputs do reviewers correct more mistakes than they introduce? The first question had a small average answer here. The second changed where review was worth spending."
    ),
    "survives": (
        "On this panel, moving to separate drafts had little average effect at fixed individual accuracy. Equal expected individual performance still permits either sign. Under bare advice, a follower and a reverser can make sharing protective. On TabFact the prospective trigger improved on both voting among the drafts and spending the same expected review count at random, including on matched complete grids."
    ),
    "alternative": (
        "The apparent advantage over always reviewing depends on a real implementation cost. Mistral often failed the response contract. Skipping unnecessary calls prevented lost answers. If an unanswered question can go to a human at little cost, correct decisions per input may be the wrong objective. Even a perfectly parsed panel could trade fewer errors on disputes for more errors on easy cases."
    ),
    "limits": (
        "The benefit over the writers on BoolQ is uncertain. Unaided Gemma scored 887.5 correct per 1,000 there versus 883.6 for adaptive review. On TabFact a uniformly chosen Qwen slot averaged 813.3 versus 820.2. This descriptive comparison cannot establish superiority to a single draft. All tasks are binary, English and from public training splits. We measured released-label agreement with one model roster and one draft bank. These observations cannot establish general reliability or an internal reasoning mechanism."
    ),
    "next": (
        "The decisive follow-up would commit in advance to a new panel and fresh sources with independently adjudicated answers. Cross the original free-form interface with constrained verdicts. Retain all unanimous cases, measure actual service cost and price errors separately from referral. If the targeting gain disappears with reliable output formatting, a deployment recommendation should change."
    ),
    "paper": (
        "The paired design, negative primary result and controlled reversal justify a focused empirical report. A general recommendation to route by disagreement needs external validation. The closest precedents already use selective verification and matched random controls."
    ),
}
