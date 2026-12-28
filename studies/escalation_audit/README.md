# Can referral logs tell us whether to replace an AI panel?

**EA1 decision · Keep the statistical result. Do not launch the proposed trial.** Ordinary referrals can identify a change in mistakes that a service never labels directly. The catch is that collecting enough information may require running panels that make additional mistakes. On the three main replays, the best practical first step was to run both candidate panels on a random sample of whole sources.

[Results and costs](evidence.md) · [Method](method.md) · [Decision rule](plan.md) · [Comparison lock](contest.md) · [Reproduction](reproduction.md)

## What should an evaluator do?

| What the service permits | First comparison to try |
|---|---|
| Either approve the same proposal or refer it | Compare how often each policy catches a bad proposal per arrival. The unknown proposal error rate cancels. |
| Both panels can be run on a sample | Record both actions. Label changes only. Where only referrals can be labeled, bound the contribution of conflicting automatic releases before buying any additional labels. |
| One panel per source, with a stable shared voter and unanimous release | Compare that voter's caught errors per arrival. With two common voters [ignore impossible releases](shared.md) under independent assignment. |
| One panel, entirely new voters, different possible automatic answers | Endpoint logs alone can be consistent with opposite rankings. Overlapping panels can identify the contrast under stability. Price the mistakes and the workload of the comparison itself first. |

**Why the distinction matters.** On 2,000 GQA questions the replacement gave 220 more correct automatic answers **and 33 more wrong ones**. It answered 48.55% of questions automatically, up from 35.90%. The observed error fraction on releases fell from 18.25% to 16.89%, yet wrong releases per 1,000 arrivals rose by 16.50 [95% source interval +4.51, +28.15]. With both panels recorded and a key on either referral, just eight conflicting releases remained unknown. Even giving all eight to the replacement left it worse by 14 per 1,000 on this batch.

In [offline replays](evidence.md) the original two-voter link, fitted pair scores and direct pairing had mean assignment standard deviations of **17.845, 10.144 and 3.930** per 1,000 respectively under a ceiling of three expected calls per available input. A simpler balanced score nearly tied the fitted one. Pairing takes six calls on selected questions. It cannot serve a hard three-call cap.

## What is worth keeping?

1. **Identification.** Under unrestricted stable votes, a connected path of overlapping panels is necessary and sufficient for a universal comparison under unanimity. For 4-of-5 release with the same dissent budget throughout, require three shared voters at each step. [Proof and counterexamples](reviews/identification.md)
2. **A sharp statistical limit.** With independent identically distributed arrivals, at least three possible valid answers, at most three votes per item, keys only on ordinary referral and no other evidence about truth, the worst case reduces to one biased coin per arrival. At a shift of ±10 per 1,000, 80% correct decisions in each direction and ≤5% false declarations at zero require **139,534 arrivals** with optimal randomized decisions. Known low referral rates can help. [Finite proof](reviews/minimax_referee.md) · [Low-referral limit](frontier.md)
3. **A price for observation.** If a fixed lottery assigns fraction $m$ to mixed triples, even the safest such design can add $2m/9$ wrong releases per input in the worst case relative to splitting traffic equally between endpoints. A robust cap of one extra mistake per thousand restricts mixing to **0.45%**. On GQA at 50% uniform mixing the replay added 3.51 mistakes per thousand, chiefly where **both** endpoints would have referred. [Safety and precision](protection.md)

## Investment decision

The [independent reviewers](reviews/interpretation.md) raised a decisive objection. We have no operator who needs different automatic answers, forbids paired sampling, can sustain reliable escalation labels and stable roles, and can safely tolerate mixed decisions at sufficient scale. [Earlier work](reviews/literature.md) covers selective verification, cancellation and comparison under partial feedback. The strongest candidate contribution is the **joint limit on statistical precision and exposure to mixed panels**. Priority remains uncertain. One directly relevant OpenReview manuscript could not be checked in full.

Neither math task had enough nonzero differences to produce a ±10-per-thousand shift at fixed frequency. GQA exceeded the 5% activity assumption for the [conditional shadow study](prospective.md). Independent human adjudication drives the proposed $422,400 ceiling. No new inference, human contact or live decisions occurred. These are computational checks and retrospective simulations. The [earlier pairwise assignment audit](../pairwise_audit/README.md) was separate and did not pass its own continuation test.

```bash
bash studies/escalation_audit/rebuild.sh --aggregates
```

[Study chronology](../../docs/research/log.md) · [Additional votes on referral](supplement.md) · [Clustered tests](batch.md) · [Reference sensitivity](sensitivity.md) · [Independent recount](reviews/turnover.md) · [Cost figure](results/figures/decision_cost.pdf)
