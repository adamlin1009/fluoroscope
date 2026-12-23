# Reproducing the seven development studies

**What can an independent reader verify?** The [seven studies](panel.csv) use three sets of evaluation cases and one set of 24 training runs. Reusing a model, prompt or table across comparisons does not add independent evidence. The original [held-out comparison](comparison/results.md) is separate and outside this replay.

| Study | Development evidence | What changes | Execution source | First results |
| --- | --- | --- | --- | --- |
| [Crossover](crossover/results.md) | 100 false and 100 true claims | Training sentence and predictive value of the named method | `8e7fcea` | `c668461` |
| [Wording](wording/results.md) | Same 200 | Wording, including win versus lose | `8e7ceb5` | `f9e9824` |
| [Order](order/results.md) | 54 false and 49 true from those 200 | All six orders where one run strictly misleads | `bc57dd4` | `9d3aa45` |
| [Averaging](ensemble/results.md) | Remaining 46 false and 51 true, combined with the order study | Average six scores before deciding | `4c9187a` | `2802699` |
| [Transfer](transfer/results.md) | 100 fresh false and 100 fresh true claims | Three new pairs of sentences and original controls | `80bb196` | `10138be` |
| [Rank reversal](reversal/results.md) | Same 200 as transfer | Both method names fixed, relation above versus below | `5be5c7c` | `23623f2` |
| [Evidence swap](evidence/results.md) | 105 fresh measurement tables, two truth assignments each | Exchange the triples, keeping the claim and row labels fixed | `087a7a7` | `ddc11c4` |

## Public arithmetic and figures

From the checkout root with uv and Python 3.12, run

```bash
bash scripts/replay_panel.sh
```

This creates fresh folders under `figures/research/` and `artifacts/reviewer/`. It needs the Python dependencies in the lockfile. It makes no model calls. It checks the paired estimates and intervals, links reused records across studies, and draws eight PDF and PNG pairs. The checks include all 294 original crossover contrasts, 192 absolute cells, the order selection and repeat summaries, and the link between each table's rank contrast and the corresponding decomposition.

The public summaries let readers verify contrasts from paired changes, examine absolute verdict counts and compare uncertainty over training blocks with uncertainty over tables. They cannot authenticate model calls, recover every prompt score, identify each exact flip, or repeat fitting. The [evidence study](evidence/README.md) exports both scores as log probability differences for each matched pair and checks the repeated display separately. The alternative threshold results can be recomputed from exported cell means. Reapplying those thresholds to individual scores requires the private records.

## Recovery from saved development scores

With the seven original study directories restored under `artifacts/reviewer/<study>-v1/`, run

```bash
bash scripts/replay_panel.sh --from-scores
```

This checks plan digests, reads the saved fits and receipts, reconstructs the study CSVs in a fresh directory and compares them byte for byte with the public copies before running the compact checks. The command leaves archives untouched and launches no cloud jobs. As with the public replay, uv may download missing dependencies. Each original directory must retain its inputs, source, plan, downloaded results and execution records. The original crossover also needs its archived analysis for the receipt and replay checks. A regenerated parent has a different identity. Report that as a separate replication with its own plan, adapter and input digests.

## Provenance

The [manifest](panel.csv) lists full Git revisions, SHA-256 digests of the original plans and private tar files, and file counts. Each source revision matches every file in that study's archived source inventory byte for byte. Some Git commits followed the start of scoring. The match establishes code identity, without establishing when a design decision was made. The crossover dispatch also preserved four launcher files matching `8e7fcea`. The result revision matches the CSVs in that archive's `analysis/` folder. Subsequent diagnostics, such as the [score decomposition](reversal/results/scale.csv) and [threshold checks](reversal/results/location.csv), were added separately. See the [chronological record](log.md).

- All studies used [Qwen3-8B](comparison/model.json) revision `b968826d9c46dd6066d109eabc6255188de91218`. The 24 final adapters matched by configuration and weight digests across all six scoring studies. The [training protocol](crossover/protocol.md) pairs assignment seeds 6101–6106 with initialization seeds 7101–7106, one pair per block. No follow-up retrained these adapters.
- Worker summaries agree on NVIDIA L40S, CUDA 13.2, Linux x86-64, Python 3.12.16, PyTorch 2.15.0, Transformers 5.27.1, PEFT 0.22.0 and Tokenizers 0.23.3. The seven source inventories include the same [uv.lock](../../uv.lock). This describes the recorded environment. It does not guarantee identical floating-point results on other hardware.
- The checked inputs, exact tokens, training checkpoints, unaggregated predictions, execution receipts and private archive contents remain local. Digests permit integrity checks by someone with the corresponding records. A reader with only this repository cannot independently establish their contents. Codex performed the local checks, including separate implementations in fresh contexts. An independent human reproduction remains outstanding.
