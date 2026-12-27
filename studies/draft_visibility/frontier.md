# Prospective frontier replication and cost envelope

**Planning estimates, 27 December 2026 UTC. No provider, account, response or billing test was made.** This proposal leaves the [earlier routing proposal](../review_value/frontier.md) intact. The primary contrast here changes only the optional packet seen by the same three reviewers. Routing is secondary. All three ceilings are alternatives. None is authorization, a target spend, a continuation sample, or a share of the old GPU budget.

## Provider contract

I checked the providers' public model and price pages. USD per million standard short-context input / output tokens, checked on the date above. Two providers also supply a different reader. These are distinct models but their errors may be correlated. The third provider supplies a reader only.

| Role | Request ID and availability reference | Input / output | Tariff |
|---|---|---:|---|
| Writer | [`gpt-6.2-sol`](https://developers.openai.com/api/docs/models/gpt-6.2-sol) | 2 / 10 | [OpenAI](https://developers.openai.com/api/docs/pricing) |
| Writer | [`claude-sonnet-5-6`](https://platform.claude.com/docs/en/models/sonnet-5-6/migration-guide) | 2 / 10 | [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) |
| Reader | [`gpt-6.3-astra`](https://developers.openai.com/api/docs/models/gpt-6.3-astra) | 8 / 40 | [OpenAI](https://developers.openai.com/api/docs/pricing) |
| Reader | [`claude-opus-5-6`](https://platform.claude.com/docs/en/models/opus-5-6/migration-guide) | 4 / 20 | [Anthropic](https://platform.claude.com/docs/en/about-claude/pricing) |
| Reader | [`gemini-4-carbon`](https://aistudio.google.com/docs/models/gemini-4-carbon) | 4 / 20 | [Google](https://aistudio.google.com/docs/models/gemini-4-carbon#pricing) |

- [OpenAI Responses](https://developers.openai.com/api/reference/resources/responses/methods/create) uses low effort, default service, `store=false` and [explicit caching without breakpoints](https://developers.openai.com/api/docs/guides/prompt-caching). Output usage already includes reasoning. Read assistant text only.
- [Claude Messages](https://platform.claude.com/docs/en/api/messages/create) uses API version `2026-10-21`, low effort, `standard_only`, no cache controls, single user message. Accept only end of turn. Check [Opus retention](https://platform.claude.com/docs/en/models/opus-5-6/migration-guide) including the 30-day requirement and exceptions. Never assume zero retention.
- [Gemini Interactions v1](https://aistudio.google.com/api-reference/interactions-api/create-interaction?api-version=v1) uses standard tier, low thinking, no stored conversation and [cache writes off](https://aistudio.google.com/docs/caching). Parse model-output text in steps. Add thought tokens to visible output once and reconcile against the total. The [generation limit](https://aistudio.google.com/docs/thinking#token-limits) includes thinking. Truncation can yield no answer.
- Each first-party adapter uses an independent, synchronous request, 2,048 output token cap, default vendor sampling parameters, no user-provided continuation or seed, tools, batch discounts, priority or automatic retries. Same settings within each reader. Low effort differs across providers. No claim of independent stochastic draws from model IDs alone. Compare repeated text, duplicate IDs, refusal, cache accounting, timing and temporal drift. Reject an unregistered model ID or changed price and re-register before replacing models. A stable alias cannot guarantee unchanged weights.

Check current availability, limits, model identifiers returned, the exact price sheet, tax, retention and rights to cross-send writer outputs again **before** dispatch. Public documentation does not establish entitlements on a particular account. Use independent provider/account spending stops or prepaid funds with no automatic top-up, and a fresh, isolated study ledger. A software ceiling bounds dispatch at the registered tariff. It cannot guarantee an external invoice when a provider changes usage semantics or an account has additional users.

## How large a bank?

One source = one question and two sets of three independent writer calls. An eligible split for one writer adds three more writer calls and 18 reader calls, including repeated panels. A mechanism split adds ten panels of three. Include two nonstudy technical checks per model. For N sources, K presampled control sources and mean writer split rate s,

```text
E[calls] = 10 + 6N + 2s (21N + 30K)
```

No charge for a counterfactual reconstruction from recorded calls. The main bill includes acquisition repeats and controls. A deployed independent or draft review instead buys three first drafts followed by three reads on triggers, without lab repeats. A deployed stop uses only the first three drafts. Never charge other arms' measurements to the policy. Model calls are not a price.

[Central planning case](results/planning.json) uses 1,200 input and 512 billed output tokens per request plus 160 extra input tokens for nonempty long notes, and 6% and 14% split rates. Short halves all counts, long doubles them. These are assumptions, not measured API lengths. P95 varies trigger frequency at central lengths.

| Ceiling | Sources / control roster | Expected splits / component splits | Expected calls | Short | Central | P95 | Long | Output cap at central input |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| $50 feasibility | 96 / 96 | 19.2 / 19.2 | 1,565 | $12.02 | $24.04 | $31.98 | $48.07 | $71.82 |
| $250 replication | 896 / 224 | 179.2 / 44.8 | 10,493 | $69.56 | $139.12 | $153.20 | $278.25 | $417.43 |
| $1,000 publication-oriented | 3,584 / 896 | 716.8 / 179.2 | 41,943 | $278.02 | $556.04 | $584.23 | $1,112.09 | $1,668.37 |

At archival split rates, expected central bills are $39.98, $219.49 and $877.50. Across 20,000 draws with those rates, 95.7%, 99.8% and 100% could finish at those lengths. At central split rates but **double** lengths, completion fell to 62.75%, 4.29% and 0.05%. This model includes a final $0.20 reservation buffer. It omits outages, taxes, length–difficulty correlation and between-time drift. A funding stop means an incomplete experiment. Never analyze whichever portion finished as the registered sample.

## Precision, including negative decisions

[Planning code](power.py) pairs the two writers on each source. Each format receives half of N. Each writer's split rate is scaled by 0.8 and 1.2 across formats. Both writers use the same uniform for their trigger with probability .40, otherwise independent uniforms. When both split they share a signed change with probability .35, otherwise they draw independently. At split correctness discordance q and signed effect d, the probabilities of +1 and −1 are (q+d)/2 and (q−d)/2, including changes involving a deferral. Central q=.15. Archive-like q=.292 includes the earlier instruction change. We also model rare splits, q=.04 at higher split rates and more strongly shared errors. See [assumptions and draws](results/planning.json). The largest Monte Carlo standard error of a proportion at 20,000 draws is 0.36 pp.

| Tier, central assumptions | Approximate 90% half-width at zero, per split | Funded directional decision at true +5 pp | Exclude ≥+5 pp at true zero |
|---|---:|---:|---:|
| Pilot | 15.26 pp | Feasibility only | Feasibility only |
| Replication | 5.00 pp | 4.0% | 11.1% |
| Publication-oriented | 2.50 pp | 72.9% | 78.0% |

The last two columns simulate the fixed source-product tests, **not** a normal approximation or an unrestricted choice among analyses. At archive-like rates the largest design reaches about 46% for +5 pp. With strong dependence it reaches 40%. The normal MDE fields in the file are local, ungated illustrations only. No design has 80% power for the service claim. Even the optimistic scenario only certified conditional equivalence in about 24% of the largest simulated cohorts because of the sparse-event safeguard. A cheap feasibility test cannot reliably estimate small discordances. Never use it to declare safety.

**How much would an adequately powered equivalence study need?** With two writers, design effect 1.102 at central assumptions, independent source groups and true zero effect, the normal approximation is (1.645 + 1.282)² × q × design effect / margin² split opportunities. At least about 3,541 opportunities on 17,704 sources would cost $2,746 at central rates for the **conditional** test. The population limit is twice as strict at 10% triggers. [Joint simulation](service_power.py) includes shifts between correct and wrong as well as against deferral. At 20% of discordances against deferral, the [simulated](results/service.json) 17,704-source design reaches 79.6% conditional power but effectively zero for the combined rule. At 70,808 sources ($10,983) the joint rule reaches 75.4%. At 88,512 ($13,729) it reaches 87.2%, or 85.9% if half of changes involve deferral. These are full-bank projections with no cost stops. They do not authorize an additional tier. The hypothetical sample would be labor-intensive. Power falls near either tolerance. No sizes estimated from post-treatment variance will replace the registered sizes.

## Human work is separate

Assume 20% extra candidates, six minutes of authoring, two four-minute readings and a five-minute adjudication for 20%, or 0.30 staff hours per enrolled original. Budget another half hour for two independently checked edits on each presampled paper that triggers for at least one writer. That probability is 0.1707584 in the central model. Budget nine minutes per intervention split for two blind ratings of three masked rationales and their plausibility. Add 2 + .02N hours of coordination. This gives the following illustrative floors, before overhead, ethics review, staff training, hard cases or rejected edits.

| Plan | Editing / reading hours | Coordination hours | USD at $40 and $75 per hour |
|---|---:|---:|---:|
| $50 | 39.88 | 3.92 | $1,889 |
| $250 | 294.64 | 19.92 | $13,280 |
| $1,000 | 1,178.58 | 73.68 | $52,669 |

Allocate a curator, at least two independent readers and a distinct adjudicator. Use independent blinded raters for the masked-note exercise. Time donated by the investigators still counts. At these rates an unconditional jump to thousands of human-authored sources is difficult to justify. Prioritize the historical audit first. For an initial technical screen, authorize the pilot only. Freeze a new roster with independent references before any replication.
