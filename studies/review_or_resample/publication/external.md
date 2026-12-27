# Audit a different task

[Command implementation](external.py) · [Adversarial cases](test_external.py)

The companion tool applies the two comparisons to a **new binary task with one writer**. It runs locally without an API or account. The scores were originally learned on Qwen writing about TabFact and BoolQ. They may be unreliable for your model. Use the tool to estimate that transfer with a sealed evaluation. Do not assume these rankings will improve your system.

## Offline example

Use Python 3.12 and the study's locked uv environment from the repository root. This example uses four **invented** inputs, two sharing a source. It includes a wrong unanimous writer, an unavailable reviewer and an invalid draft. Every demonstration vote is hand-constructed. The example tests the interface and cannot establish an effect.

```bash
set -euo pipefail
d=studies/review_or_resample
demo="$d/publication/example"
tmp="$(mktemp -d)"
tool=studies.review_or_resample.publication.external
s=$(uv run --locked --project "$d" --python 3.12 python -m "$tool" plan \
       "$demo/starts.ndjson" "$tmp/scores.ndjson")
b=$(shasum -a 256 "$demo/observations.ndjson" | awk '{print $1}')
uv run --locked --project "$d" --python 3.12 python -m "$tool" assess \
  "$tmp/scores.ndjson" "$demo/observations.ndjson" "$demo/references.ndjson" \
  --scores-hash "$s" --observations-hash "$b" > "$tmp/report.json"
printf 'Aggregate report in %s\n' "$tmp/report.json"
```

## Rollout order

1. Fix the task definition, comparison, eligibility rules, prompts, roster and expected costs. Choose distinct source groups before sampling. Keep linked questions in the same group. Keep the references elsewhere. Preserve all attempts.
2. Generate exactly three independent drafts in separate contexts. Write one UTF-8 JSON object per line like [starts](example/starts.ndjson). `id` and `group` must be nonempty strings. `task` is the entire rendered task, including evidence. Use `YES = 1`, `NO = 0` and JSON `null` for missing responses. Each delivered text should end with a verdict line. Provide null text for null votes. `plan` accepts only these fields. It scores valid triples and writes a **private** file containing the initial votes, identifiers and frozen risk and value scores. Commit only the printed SHA-256 digest and a timestamp before generating or viewing further evidence. Freeze the actual files outside version control.
3. For allocation alone, supply `additional: []` and a three-reader by three-draft grid. To compare review to sampling as well, generate three more writer responses and extend the grid to all six. Use one width throughout. Give each reader the source and exactly one draft in a fresh context. Include every item, including unanimous triples. If a draft is missing its whole column is null. Missing votes keep their probability mass. Save [observations](example/observations.ndjson), then commit their digest before inspecting references.
4. Supply a separate local [reference file](example/references.ndjson), one binary answer per input. Pass the previously recorded digests to `assess`, which checks both byte streams before reading the reference file. Timestamps, sufficient blinding, correct source grouping, no leakage through prompt text, consistent column order and the authenticity of these records remain your responsibility.

The six-slot `review_minus_sample6_pp` averages all 20 starts and integrates six assignments per start. Only valid splits trigger more calls. The allocation comparison uses just the first triple to rank all valid inputs. Each rule selects exactly the named percentage in expectation with uniform tie allocation. Its gains are measured relative to keeping that triple's majority. Random and split-first have equal quotas to both learned policies. At 100% all four policies coincide. A required missing vote defers the entire assignment. An invalid writer start always defers.

All count fields within `_per_1000` use the full input denominator, including components restricted to unanimous writers. `lost_to_deferral` counts lost correct decisions only. Fields ending in `_pp` give a point and paired 2.5th and 97.5th bootstrap percentiles in percentage points. The default 10,000 seeded replicates resample whole sources and refill quotas each time. Aggregate quotas and effects weight **inputs** equally, so larger source groups contribute more. Sparse outcomes, discontinuous cutoffs and small samples require particular caution.

This transfer check does not measure deployment costs, provide the paper's multi-task weighting, freeze new model environments, or audit upstream data selection. It assumes the panel would apply to all valid triples and cannot score selectively collected reviewer votes as though they were fully observed. Use the main [assignment](../estimands.md) and [allocation](../../review_value/estimands.md) tools and precommit your own acquisition for a complete replication.

## Independent numerical checks

A separate AI reviewer wrote the [counterimplementation](validation) using invented inputs. It explicitly permutes slots, expands source multiplicities, refills score blocks and interpolates empirical percentiles. The two enumeration checks cover 314,928 fixed-start examples and 1,458 six-slot examples, including 2,064,528 assignments in all. The former crosses every binary start, both labels and all 19,683 three-by-three grids of binary or missing reader votes. The latter crosses all ternary six-slot writer banks with both labels and samples reader grids. Across 12 reports with 21,800 resamples, 4,122 numerical entries agreed within $5\times10^{-13}$. This checks the tool's arithmetic on constructions. It supplies no evidence about the utility of a model.

```bash
for check in assignments quotas interface; do
  uv run --locked --project studies/review_or_resample --python 3.12 \
    python -m "studies.review_or_resample.publication.validation.$check"
done
```
