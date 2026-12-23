# Reading notes for experiment design

Working notes from a targeted search on 2026-12-18 UTC. This is an initial novelty check. The search used primary paper pages and abstracts for related work and the full benchmark write-up for the reference. The papers below vary in review status. Recheck full methods and versions before relying on them in a submission.

## What the reference changes

The [PreTrainBench ApexLM report](https://pretrainbench.org/papers/1123-192759-70e0/) is an agent-generated account of a pretraining run. It pairs experimental comparisons with hardware measurements and records failures, including cases where conclusions change when the compute budget is defined differently. Its host distinguishes the agent's own validation scores from the independent private benchmark. This is a useful example of documentation and presentation. It does not validate our experimental design.

For Fluoroscope, match training exposures, data order, initial weights and update budgets. Report throughput separately. Use the same tables across evaluation conditions. Keep evaluation decisions, code versions and reasons for retiring variants visible. Distinguish synthetic development tables from reserved test tables and both from an independent replication. Our held-out split is reproducible from public generator code, so it cannot provide the same protection as a private external benchmark.

## Closest comparisons and how they constrain the claim

| Reading | Relevant evidence | Consequence for Fluoroscope |
| --- | --- | --- |
| [Wei et al., synthetic data and sycophancy](https://arxiv.org/abs/2308.03958) | Tests user opinions on arithmetic and fine-tunes with synthetic examples to reduce agreement bias. | Correct answers and synthetic arithmetic are established tools. Compare how a controlled change in the predictive value of a hope affects later decisions. |
| [Sharma et al., sycophancy and human feedback](https://arxiv.org/abs/2310.13548) | Examines how agreement with a user's position affects human and model preferences. | Our intervention changes the input distribution while retaining correct supervised targets. It cannot identify what happens in human preference optimization. |
| [Shuieh et al., spurious correlations in post-training](https://arxiv.org/abs/2505.05704) | Varies shortcut strength in synthetic tasks and compares several training objectives. | A model learning a useful training shortcut would be unsurprising. Match a non-social cue and test transfer before attributing any excess to the social framing. |
| [Yang et al., emergence across training stages](https://arxiv.org/abs/2611.10045) and [Yao et al., stage and interaction differences](https://arxiv.org/abs/2610.37788) | Measure behavior across existing checkpoints. The framing of a single assertion and a conversational challenge matter. | Much of the behavior can precede preference optimization. [Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) starts as an already post-trained checkpoint. Here “base” means before our LoRA fit. |
| [Xu et al., knowledge margins and deference](https://arxiv.org/abs/2612.13486) | Separates distance to a decision boundary from the displacement caused by a user's claim. | A format with more flips can simply put more items near the boundary. Inspect continuous shifts, both components and the locations of the crossings. |
| [Shapira et al., in-context updating](https://arxiv.org/abs/2610.28325) | Reports source-dependent updating beyond user claims, with overlap in the mechanisms involved. | A stated hope carries no explicit factual assertion. Compare it with arbitrary tags and informative evidence, and check that reducing bias preserves legitimate updating. |
| [Zhang et al., SciSycEval](https://aclanthology.org/2026.findings-emnlp.1501/) | Varies the task and authority around flawed scientific premises. | Scientific assistance already has relevant benchmarks. Our binary mean comparison cannot represent peer review in general. Test independently written claims and report failures of transfer. |
| [Gupta et al., cue-induced bias representations](https://arxiv.org/abs/2607.18114) | Compares probing, transfer and interventions for multiple bias types. | Decoding a stated cue alone would contribute little. Ask whether a frozen readout predicts behavioral change beyond prompt features and whether an intervention is specific. |
| [Hewitt and Liang, probe controls](https://arxiv.org/abs/1909.03368) and [Heimersheim and Nanda, activation patching](https://arxiv.org/abs/2404.15255) | Develop controls for probe interpretation and discuss how patching metrics affect causal conclusions. | Retain the text baseline and within-table label control. Compare any future patch with a sham, a matched unrelated direction and truth retention at the same intervention size. |
| [Ye et al., sycophancy taxonomy](https://arxiv.org/abs/2605.21778) and [Jhaveri et al., confirmation bias in search](https://arxiv.org/abs/2604.02485) | Distinguish related social behaviors and investigate which evidence agents seek. | Label the present outcome preference-conditioned false approval. Evidence selection is a distinct outcome requiring its own validated instrument. |

## Candidate contribution and disconfirming evidence

Can one isolate the effect of changing only the correlation between **a pre-experiment hope and the true winner** during correct-answer training, then determine whether that effect transfers when evaluating evidence takes more work? The cleanest added value would be a reproducible direct comparison with an equally informative non-social cue, paired measures of accuracy and preference sensitivity, and a documented boundary where the effect fails. This narrow combination is a candidate contribution. No priority claim follows from this search.

If both cues produce the same effect, ordinary shortcut learning remains sufficient. If only distances from the threshold change, the evidence supports a change in confidence or task handling. If the phenomenon disappears under equally easy paraphrases, restrict the claim to these templates. An accurately measured negative result can help rule out an overly broad story about what correct-label training teaches.

## What the wording comparison can add · 2026-12-23

The [working plan](wording/plan.md) reuses tables, adapters and two already observed prompts. These papers narrow the claim we should pursue. This is a targeted methods check, with no claim of priority.

| Prior work | Consequence for this study |
| --- | --- |
| [Warstadt et al., MSGS, pp. 3–4](https://arxiv.org/pdf/2010.05358#page=3) trained classifiers where linguistic and surface features could both explain labels, then tested examples that separate those features. | In our wish training, the desired winner and named method coincide. The lose condition makes them disagree. This test of generalization has precedent. One verb swap also introduces an unfamiliar word in that position. |
| [Shuieh et al., §3 and Table 1](https://arxiv.org/pdf/2505.05704#page=3) varied spurious associations in synthetic post-training tasks, including math and document questions. | The narrow question is whether changing which valid method a sentence names during correct-answer training changes the use of that cue under two different sentence types. A general observation that models learn shortcuts adds little. |
| [Dubois et al., Figure 1 and methods](https://arxiv.org/pdf/2602.23971#page=5) varied framing, perspective, certainty and affirmation versus negation and studied both language and choices. | Keep the speaker and the evidence question fixed. Our verb switch changes the intended winner. It does not test a grammatical negation intervention or free-form agreement. |
| [Bhalla and Gligorić, SWAY, Appendix A.11.3](https://arxiv.org/pdf/2604.02423#page=23) varied the direction of framing pressure and separately examined sensitivity to supporting or refuting evidence. | A useful control for future work would change the actual winning method while preserving the named method and numerical difficulty. A model insensitive to both evidence and wishes would be a poor reviewer. |
| [Wei et al., §3 and Appendix B](https://arxiv.org/pdf/2308.03958#page=3) evaluated objectively false arithmetic statements with and without a user opinion. | Our cue expresses a hope before the observations, with no assertion about what happened. Keep false approvals, true acceptances and score shifts separate. |

A potential contribution is a controlled comparison of how much the named method, desired outcome and training wording each predict the change in evidence judgments. Even if the win/lose contrast is robust, the experiment cannot show intent or identify a causal pathway inside the model. A matched change of evidence would probe an important alternative to social agreement, namely a change in how reliably the model compares the two rows.

## Table order and the scope of an order result · 2026-12-23

[Yang et al., TableFormer](https://aclanthology.org/2022.acl-long.40/) tested row and column perturbations on table reasoning datasets and proposed an encoder invariant to those reorderings. [Dong et al., The Power of Order](https://arxiv.org/abs/2605.00445) studied how model outputs vary under table layouts and identified particularly damaging permutations. Order dependence also appears beyond tables. [Chen et al.](https://arxiv.org/abs/2402.08939) tested changes to premise order, including in mathematics. These are checks of the authors' public abstracts, not an exhaustive review.

The [paired order study](order/plan.md) asks a narrower question. Does placing the one misleading observation last change false approvals when all six permutations receive equal weight? We keep the headers fixed and move paired values, so the indexed run assignments change. The arithmetic and correct verdict are invariant. We separately measure whether this position modifies reliance on an irrelevant method name after changing its training reliability. Evidence that order affects performance alone would be insufficient for a novelty claim.

## What can averaging across orders establish? · 2026-12-23

[Ashury-Tahan et al., The Mighty ToRR](https://arxiv.org/abs/2502.19412) evaluate table reasoning across datasets and representation formats. [Huang et al., PCFJudge](https://arxiv.org/abs/2603.20562) combine several candidate orders when judging factuality. A demonstration of order sensitivity or a proposal to average reordered judgments alone would therefore be a weak novelty claim.

In the [six-order comparison](ensemble/plan.md), permutations act on paired measurements inside one table. Averaging across every order guarantees that the aggregate is invariant to the starting order, assuming identical scoring of each permutation. That mathematical property does not guarantee greater accuracy. The informative comparisons are error rates relative to one random order, the additional inference cost and whether the interaction between training and evaluation wording survives removal of order variation. Either result concerns this particular synthetic decision task.
