# Review or Resample?
### When should language models distrust their own consensus?

[**Adam Lin**](https://adaml.in/) · Independent research · December 2026

[**Zenodo preprint**](https://doi.org/10.5281/zenodo.25822701) · [**PDF**](https://adamlin1009.github.io/review-or-resample/paper.pdf) · [**Interactive article**](https://adamlin1009.github.io/review-or-resample/) · [Code](#repository-map) · [Results](#principal-findings) · [Reproduction](#reproduction) · [Citation](#citation)

Three answers from one language model split 2–1. Should the next three calls go to the same model, to reviewers who see its drafts, or to those reviewers answering independently?

**Across 7,647 source groups on five binary tasks, consulting other models improved agreement with benchmark references.** Draft review produced 75.24 correct decisions per 100 inputs versus 73.60 for resampling. The same reviewers achieved a similar gain without seeing the drafts.

## Principal findings

| Comparison | Change in correct decisions per 100 inputs | 95% interval |
|---|---:|---:|
| **Draft review minus resampling** · primary | **+1.64** | **+1.37 to +1.93** |
| Independent answers minus resampling | +1.69 | +1.27 to +2.12 |
| Draft review minus independent answers | −0.05 | −0.34 to +0.24 |

Compared with independent answers, review yielded **0.68 more wrong answers** (0.39 to 0.97) and **0.63 fewer deferrals** (0.46 to 0.81) per 100 inputs. The [reader instructions were identical](docs/research/closeout.md#reader-prompt-correction). The advice heading, content and extra context arrived together. The interval allows a modest gain or loss.

[![Review versus resampling across five tasks. The mean gain was 0.19 points for Qwen, with an interval crossing zero, and 3.10 for OLMo.](studies/review_or_resample/report/figures/panel.png)](studies/review_or_resample/report/figures/panel.pdf)

*The gain was clear for OLMo and inconclusive for Qwen. The prespecified cross-writer criterion failed.* [Estimates](studies/review_or_resample/report/review_or_resample.csv) · [Decision](studies/review_or_resample/assessment.md)

**Which cases merit review?** A [second registered test](studies/review_value/assessment.md) used 3,647 of the same inputs, with OLMo and three tasks unseen during fitting. At a 10% review quota on valid starts, ranking by predicted review benefit versus writer error risk was inconclusive at **+0.18 correct decisions per 100 inputs** (95% interval −0.26 to +0.56). Neither rule selected unanimous answers.

## Design and limits

- Qwen3-8B and OLMo-2-1124-7B-Instruct each generated six answers per input on TabFact, BoolQ, SEM-TAB-FACTS, SciTail and RuleTaker.
- We averaged over all 20 starting triples. Unanimous votes stood, invalid starts deferred and splits triggered three calls. Resampling used all six votes. Review averaged over all six assignments of one draft each to Llama, Gemma and Mistral.
- The first comparison weights tasks and writers equally. Deferrals remain in the denominator. Intervals use 10,000 paired source resamples conditional on these responses. Secondary intervals are pointwise.
- Equal call budgets allowed different token use, latency and cost. Transfer to other models and independently adjudicated questions remains open.

[Action preregistration](studies/review_or_resample/preregistration.md) · [Allocation preregistration](studies/review_value/preregistration.md) · [Compute accounting](studies/review_or_resample/costs.md) · [Final decision](docs/research/closeout.md)

## Repository map

| Question | Where to look |
|---|---|
| Who should get three more calls after a split? | [Study 1](studies/review_or_resample/) · [Scoring and recount](studies/review_or_resample/recount.py) |
| Which questions should get a second opinion? | [Study 2](studies/review_value/) · [Routing audit](studies/review_value/audit_routing.py) |
| Where does a reported number come from? | [Figures](studies/review_or_resample/report/figures/) · [Tables](https://adamlin1009.github.io/review-or-resample/tables.zip) · [Estimate ledger](studies/review_or_resample/report/reported_numbers.csv) · [Analysis code](studies/review_or_resample/publication/) |
| What else was tried? | [Research archive](docs/research/archive/README.md) · [Negative results](docs/research/negative-results.md) · [Research log](docs/research/log.md) |

## Research contributions

Adam Lin set the research questions, directed the experiments and introduced Roundtable to challenge design choices and interpretations. In an [earlier exploratory study](docs/research/roles/README.md), a control prompted by those critiques exposed a comprehension failure that limited what could be claimed about preference tracking. [Appendix I](https://adamlin1009.github.io/review-or-resample/paper.pdf#page=28) describes AI assistance with design, implementation, analysis, verification and writing. The work has no external peer review or independent human validation.

## Reproduction

These commands reproduce [v1.0.2](https://github.com/adamlin1009/review-or-resample/releases/tag/v1.0.2). The [manuscript corrections](docs/research/closeout.md#manuscript-corrections) address a comparison with prior work, split votes and review quotas. The estimates, figures and registered decisions are unchanged.

Use Python 3.12, [uv](https://docs.astral.sh/uv/) and [Tectonic](https://tectonic-typesetting.github.io/). The provenance check requires full Git history.

```sh
git clone https://github.com/adamlin1009/review-or-resample.git
cd review-or-resample
git checkout v1.0.2
python3 -m studies.review_or_resample.publication.provenance
python3 -m studies.review_or_resample.publication.checks
bash studies/review_or_resample/publication/reproduce.sh --png --out build/report
(cd build/report && shasum -a 256 -c SHA256SUMS)
```

Public aggregates suffice for verification and rebuilding without model calls. Replaying generation, reference joins or source-level resampling requires private records. [Tests and build options](studies/review_or_resample/publication/README.md) · [Verification limits](studies/review_or_resample/publication/privacy.md)

### Offline article

Extract the [v1.0.2 report](https://github.com/adamlin1009/review-or-resample/releases/download/v1.0.2/review-or-resample-v1.0.2-report.zip) and open `index.html`. In a clone, open [`studies/review_or_resample/report/index.html`](studies/review_or_resample/report/index.html). After rebuilding, open `build/report/index.html`. Keep the PDF and tables alongside the HTML.

## Citation

Lin, A. (2026). *When Should Language Models Distrust Their Own Consensus? Predicting the Value of External Review* [Preprint]. Zenodo. [https://doi.org/10.5281/zenodo.25822701](https://doi.org/10.5281/zenodo.25822701)

[Corrected manuscript (v1.0.2)](https://github.com/adamlin1009/review-or-resample/blob/v1.0.2/studies/review_or_resample/report/paper.pdf) · [Citation metadata](CITATION.cff)

## Licensing

Original software is available under the [MIT License](LICENSE). Adam Lin’s original manuscript, article text, figures and documentation are available under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). See [licensing and attribution](LICENSING.md) for the scope of each license and exclusions for data, supplied references and third-party material.
