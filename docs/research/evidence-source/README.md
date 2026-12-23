# Can published measurements support a paired evidence test?

**Source feasibility only.** The [Bake Off Redux study](https://arxiv.org/pdf/2304.13029#page=6) reports test accuracies of time-series classifiers, using 30 resamples. ID 0 uses the original UCR split. We inspected the first three aligned columns, IDs 0, 1 and 2, from every accuracy file in the [authors' convolution category](https://github.com/time-series-machine-learning/tsc-bakeoff-2024/tree/dd42ab72a5ade8f7fdacc36e66eb9fb23d7fbe62/results/convolution). All six files have the same ordered 112 datasets. We used no language model to score the comparisons.

The proposed research question concerns whether an AI reviewer responds to evidence that changes the correct verdict. We could keep the same claim, writer's cue and row order, and exchange which anonymous method receives each observed triple of scores. The comparison would use published measurements in a constructed task. Its answer concerns only the arithmetic mean of the three numbers shown. It cannot establish which classifier is better on average over the full experiment or how a model behaves in peer review.

## What survives rounding?

[Summary](summary.csv) · [Source hashes](files.csv) · [Calculation](../../../scripts/evidence_source.py) · [Research log](../log.md#2026-12-23--independent-measurement-source-feasibility)

Each dataset yields 15 unordered method pairs. The 1,680 comparisons reuse measurements. They cannot be treated as 1,680 independent observations. For each method, first sum the three exact decimal accuracies from the source. Separately convert each individual accuracy to a percentage and round to the nearest integer, ties to even, before summing. Comparing sums is equivalent to comparing means here.

| Outcome | Comparisons | Distinct datasets |
| --- | ---: | ---: |
| Original sum tied | 132 | 38 |
| Displayed sum tied | 284 | 83 |
| Both tied | 127 | 34 |
| Non-tied winner reversed by rounding | 10 | 9 |
| Same non-tied winner | 1,381 | 105 |
| Same winner after removing near-zero raw differences | 1,373 | 105 |
| Of these, one run strictly favors the loser and two favor the winner | 221 | 70 |
| Among the 1,373, a majority of runs favors the loser | 16 | 13 |

Rows overlap. The first two rows include the third. An independent check identified eight nominal agreements with extremely small raw differences. For the subsequent rows marked `stable` in the CSV we require the absolute difference of raw three-run sums to exceed 10⁻¹¹ percentage points. This post hoc guard addresses numerical precision only. It says nothing about statistical significance. The 1,373 comparisons give 1,141 distinct displays up to exchanging the two rows. A source dataset can contribute multiple displays, and datasets in the same benchmark can be related.

## What can a shortcut do?

On the 1,373 comparisons above, a rule selecting the winner of more individual runs is correct **1,266 times**, ties 91 times and is wrong 16 times. A tied run gives neither side a win. On the 221 comparisons with one strictly misleading run, majority vote is correct by construction. A model could therefore pass every case in this subset without comparing the means.

| Rule | Correct | Tied | Wrong |
| --- | ---: | ---: | ---: |
| Use only split 0 | 911 | 336 | 126 |
| Use only split 1 | 1,010 | 248 | 115 |
| Use only split 2 | 987 | 283 | 103 |
| Count runs won | 1,266 | 91 | 16 |

These are deterministic counts for the candidate pool. The later [paired study](../evidence/README.md) selected one comparison per eligible dataset. A strong result over the pool would be compatible with a shortcut. Testing sensitivity to the displayed evidence is a narrower objective than establishing computation of a mean. The 13 datasets where a majority can mislead offer little independent coverage for the latter question.

## Reproduce the source audit

The repository distributes only summary counts and digests. The command downloads the six published CSVs into a fresh ignored directory, checks their contents and compares the regenerated summary. It uses Python 3.12 and the standard library. See the [upstream repository and correction notice](https://github.com/time-series-machine-learning/tsc-bakeoff-2024/tree/dd42ab72a5ade8f7fdacc36e66eb9fb23d7fbe62) for provenance.

```bash
set -e
mkdir -p artifacts/research
d=$(mktemp -d artifacts/research/source.XXXXXXXX)
rev=dd42ab72a5ade8f7fdacc36e66eb9fb23d7fbe62
base="https://raw.githubusercontent.com/time-series-machine-learning/tsc-bakeoff-2024/$rev/results/convolution"
for method in Arsenal Hydra MR-Hydra MR MiniROCKET ROCKET; do
  file="${method}_accuracy.csv"
  curl -fsSL "$base/$file" -o "$d/$file"
done
uv run --no-project --python 3.12 python -I -S scripts/evidence_source.py "$d" > "$d/summary.csv"
cmp docs/research/evidence-source/summary.csv "$d/summary.csv"
```
