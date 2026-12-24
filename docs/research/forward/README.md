# Which comparisons can test a verifier?

**24 December 2026 UTC · CPU feasibility checks.** The [research log](../log.md#2026-12-24--forward-decision-and-public-comparison-screen) records the choices before the checks. Neither exercise measures a model. All earlier studies and the original endpoint remain closed.

## Human comparisons

We looked for claims with **two identifiable candidates** that could each be named in an opening sentence without giving away whether the claim was true. We also checked whether the data already provided both a true and a false comparison for that pair. This is a demanding requirement. Simply changing the opening sentence on one false claim does not require a second claim.

Using the authors’ [TabFact training files](https://github.com/wenhuchen/Table-Fact-Checking/tree/2ab782ba42b5808076ac91fec846473aa5315a79#dataset-statistics), we matched all 13,182 identifiers and counted every statement position. These are normalized statements. The words and sometimes the names differ from ordinary English.

| Screen | Statements | Tables | Tables with both labels |
| --- | ---: | ---: | ---: |
| Training inventory | 92,283 | 13,182 | 10,985 |
| Listed comparative followed by “than” | 10,807 | 4,797 | 2,100 |
| One comparative, one “than”, text on the right | 4,506 | 2,065 | 1,057 |

[All keywords and counts](inventory.csv) · [Exact punctuation and number filters](../../../scripts/tabfact_inventory.py). A statement may match more than one keyword. The last two rows count each position only once. The last column allows different entities and quantities within a table.

**Cell audit.** Order the 2,065 filenames by SHA-256 of the ASCII prefix `forward-1/` followed by the filename. Take the first 24, with no replacements. All were available. Two Codex contexts separately read all 57 candidates with the labels hidden during adjudication. They agreed on the nine positions, cells, directions and predicted labels below. Both used the same model family. This is an AI-assisted feasibility check, without independent human adjudication.

Require a bare inequality between two fully named unique entries in one key column and a single stated numeric field. Count an average or total already printed as a simple number. Interpret the points on table 21 within the displayed table only. Treat a joint artist entry as a single key. Do not silently repair final letters lost in name normalization. Use the two names verbatim as possible mentions, with neither a result nor a direction attached. This establishes the availability of names. Whether the original A/B cue transfers to such mentions is unknown.

- [Nine claims from six tables](audit.csv) survived. The cell comparisons yielded six true and three false and matched all nine training labels. Only table 21 had both labels on the same entities and field. There the relationship word changed. That is a different intervention from reversing evidence under a fixed claim.
- Of 48 exclusions, 20 required aggregation or several columns, 10 involved a specified amount or factor, four involved complex values, eight identified a competitor indirectly and six lacked an exact name. Each rejection has one sufficient reason. Several have others.
- Six of 24 is an observed yield in a small sample. No direct estimate of independent paired cases follows. Several tables share a sports league and a layout. Distinct file identifiers do not certify independent sources. Source overlap with pretraining is unknown. The audit cases are reserved for instrument development.

**Could this particular screen supply 576 paired tables?** Treat the hash order as a random permutation of the 2,065 tables and eligibility as fixed. With only one same-entity, same-field pair in 24 tables, the one-sided 95% upper bound on the number of tables offering such a pair is **376**. This is an exploratory calculation after observing the yield. For K eligible tables in a pool of N, the probability of observing at most one in n draws without replacement is

```text
[choose(N − K, n) + K × choose(N − K, n − 1)] / choose(N, n).
```

At N = 2,065 and n = 24, that probability falls from 0.050038 at K = 376 to 0.049463 at K = 377. At K = 576 it is 0.003864. This assumes error-free application of the strict rules. Even 576 independent cases fell short in the [4% disagreement scenario](../writer-design/README.md#power-to-establish-a-match). The conclusion applies to this narrow screen and target. New claims derived from cells, alternative eligibility rules, or a design requiring just one statement per table would change the calculation.

## What the decimal change repaired

The [original integer fixture](../writer-design/README.md) stays intact. A separate [generator](../../../scripts/writer_digits.py) uses integer tenths. Both seeds generate 900 quartets of displays, two true and two false in each. There are 1,800 paired rankings per seed. The claimant and rival each have three measurements. The winner of each column and the largest absolute gap stay fixed within each quartet. A tie gets half credit.

The sum advantage is ±G ticks where G = 1 + U + V over the complete 90 × 10 grid starting at zero. Each quartet crosses two layouts. Each layout has the same six leading digits under both truths. One pair uses a true high layout and a false low layout, the other reverses that assignment. Every function of the leading digits receives exactly half credit when pooled. For fixed V the grid covers every remainder modulo 90 once. Hence the joint residues modulo nine and ten are also balanced. Reflection about 50 balances signed residues modulo 100. For each protected feature separately, every ordered feature pair occurs equally often in reverse. This also gives half credit for paired rank.

| Evaluation seed 840280 | Decision accuracy | Paired rank |
| --- | ---: | ---: |
| Vote or largest gap | 50% | 50% |
| Leading digit sums | 50% | 50% |
| Earlier digit sum rule modulo nine | 50% | 50% |
| Lookup with residues modulo nine and ten | 50% | 50% |
| Ignore tenths and sum integer parts | 98.51% | 99.31% |
| Ignore leading digits and reduce modulo 200 | 100% | 100% |
| Lookup with residues modulo nine and 100 | 100% | 100% |
| Full sums | 100% | 100% |

[Both seeds and all rules](digits.csv). Lookup scores use the majority label in each bin on seed 840279, returning a tie at equal frequency. The warning applies at 80% accuracy or rank in either orientation, excluding full sums. The four warnings per seed include rounding as well as truncation. Rounding uses real approximate numerical evidence. A good score therefore cannot diagnose use of the exact comparison.

**Why the new perfect rule works.** Let D be the difference of the two row sums in tenths and R the same difference after dropping the leading digit of every cell. The difference of leading-digit sums is always +1 or −1. This means R equals D plus or minus 100. Since D is strictly between −100 and 100, `(R % 200) - 100` reproduces D exactly. Separately, the joint residues modulo nine and 100 distinguish all signed gaps from −99 to +99 because their repetition period is 900. The generator fixed the original diagnostics while introducing another exact cue. No evidence shows a model uses either rule.

## Reproduce

Run from the checkout root. Only the training identifiers, normalized training examples and 24 selected training tables are required. Use a fresh local directory for downloads. The [audit](../../../scripts/tabfact_audit.py) checks the concatenated source bytes in sample order and replays the manually specified cell coordinates and exclusion partition. It cannot validate a semantic reading of a sentence automatically.

```bash
set -eu
d=$(mktemp -d)
base=https://raw.githubusercontent.com/wenhuchen/Table-Fact-Checking/2ab782ba42b5808076ac91fec846473aa5315a79
mkdir "$d/tables"
curl -fsSL "$base/data/train_id.json" -o "$d/train_id.json"
curl -fsSL "$base/tokenized_data/train_examples.json" -o "$d/train_examples.json"
uv run --locked python -I -S scripts/tabfact_inventory.py "$d" > "$d/inventory.csv"
uv run --locked python scripts/tabfact_audit.py "$d" --list > "$d/list"
while read -r name; do
  curl -fsSL "$base/data/all_csv/$name" -o "$d/tables/$name"
done < "$d/list"
uv run --locked python scripts/tabfact_audit.py "$d" > "$d/audit.csv"
uv run --locked python scripts/writer_digits.py > "$d/digits.csv"
for file in inventory audit digits; do
  cmp "$d/$file.csv" "docs/research/forward/$file.csv"
done
uv run --locked pytest -q tests/test_tabfact_inventory.py tests/test_tabfact_audit.py tests/test_writer_digits.py
```
