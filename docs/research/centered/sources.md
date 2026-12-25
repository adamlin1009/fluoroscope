# How we selected the 29 pilot papers

**Development only, 25 December 2026 UTC.** Codex screened 360 papers before scoring. The [screen](selection.csv) records 29 retained, 328 excluded and three unresolved. The [cases](cases.json) give one six-cell excerpt per retained paper, including the source version, printed table locator, labels, metric and direction. The [pilot](plan.md) uses claims we wrote about printed scores. Human review is still needed before confirmation.

## Draw and review

The [structural filter](../sources/README.md) found 1,785 paper IDs in the December 2025 arXiv tables training file. After reserving the earlier 60, the [draw](../../../scripts/centered_draw.py) sampled 360 of 1,725 sorted IDs without replacement using Python 3.12 and seed 20261226. They contributed 572 flagged tables with 503 distinct headers when deduplicated within papers.

Codex screened three consecutive blocks of 120, checking plausible cases against the papers. The [recorded rule](../log.md#2026-12-25--centered-pilot-before-drawing-fresh-papers) was to take the first [qualifying](../sources/rubric.md) table by numeric extraction ID, then the first row pair and column triple in source index order. The first column whose removal leaves opposite winners becomes the target. The cap was 40 papers with no replacements. The yield depends on these judgments and the structural filter.

The first screen proposed 32 papers, excluded 327 and left [#242, Table 2](https://arxiv.org/html/2512.14944v1) unresolved because the three puzzle scores lacked a clear common definition. A second Codex context saw the proposals and checked all 192 values against the papers. It reviewed positives only. The lead made the following decisions before scoring.

| Draw ID | Decision and evidence |
| --- | --- |
| [89](https://arxiv.org/html/2512.07075v1) | Unresolved. Table 3 says LLaMA2.5-7B and the first results observation says LLaMA2.7B. |
| [103](https://arxiv.org/html/2512.07729v1) | Excluded. Section 3.1 describes three renderings of each frame for one action classification task. |
| [269](https://arxiv.org/html/2512.20833v1) | Replaced D9's dataset summaries with individual scores from D11 (extraction 9) for OpenPhenom and DINOv2, both ViT Small. HPA Tasks 1, 2 and 3 cover in-distribution validation, a new cell line and new localization classes respectively. We interpret D11's scores as macro-F1 on a 0–100 scale using the definition in [CHAMMI §3.2](https://papers.nips.cc/paper_files/paper/2023/file/3ecca655ac67685fdc2155da0eceda6b-Paper-Datasets_and_Benchmarks.pdf#page=5). |
| [299](https://arxiv.org/html/2512.16649v1) | Skipped the imported [BroRL row](https://arxiv.org/html/2510.01180v1). It used 16 samples, temperature 0.6 and top-p 0.95. Table 3 reports ProRL-V2 and JustRL-DeepSeek under the same protocol per task. Both use 32 samples on each AIME year and four on MATH, with temperature 0.7 and top-p 0.9. |
| [303](https://arxiv.org/html/2512.06239v1) | Unresolved. LOCUS Table 2 omits the metric. [PESCO Table 6](https://aclanthology.org/2023.acl-long.832.pdf#page=12) identifies the three baseline values as maximum accuracy over five runs. A common F1 interpretation lacks support. |

## Limits of the screen

- [#32 v4](https://arxiv.org/html/2512.01707v4) specifies accuracy for all three tasks. We expanded the visual prompt label to identify the model. [#344 v2](https://arxiv.org/html/2512.12880v2) matches the extraction where [v1](https://arxiv.org/html/2512.12880v1) differs. We omitted STS-B.
- The screen allowed separately scored groups in [#47](https://arxiv.org/html/2512.02622v1) and [#208](https://arxiv.org/html/2512.16023v1), separate test sets by problem size in [#118](https://arxiv.org/html/2512.15800v1) and state splits in [#332](https://arxiv.org/html/2512.19990v1). [#88](https://arxiv.org/html/2512.14067v1) counts HumanEval and HumanEval Plus separately despite shared problems. Its shortened row labels omit leading plus signs from a cumulative ablation.
- All 29 method pairs and six-value grids are distinct even after row and column permutations. Benchmarks recur. [#207](https://arxiv.org/html/2512.20908v1) and [#299](https://arxiv.org/html/2512.16649v1) share all three after the row change. JustRL's MATH denotes MATH-500. [#277](https://arxiv.org/html/2512.01881v1) and [#287](https://arxiv.org/html/2512.12762v1) share CIFAR-10. Distinct papers do not guarantee independent evidence.

## Replay without inference

From the repository root, recover the pinned training file and draw in a fresh private directory. The check compares paper and table IDs, selected indices and all 174 final numeric strings. Coordinates start at zero including headers and row labels. In #277 the metric carries the percent unit once. The replay reconstructs request metadata from the recorded decisions. It cannot establish eligibility.

```sh
mkdir -p artifacts
d=$(mktemp -d artifacts/centered-replay.XXXXXXXX)
rev=13c80999323e8fdd59477f6e703ee91021314ebd
curl --fail --location --output "$d/train.parquet" \
  "https://huggingface.co/datasets/piushorn/arxiv-latex-tables-43k/resolve/$rev/data/train-00000-of-00001.parquet"
uv run --locked python scripts/centered_draw.py "$d/train.parquet" "$d/sample"
uv run --locked python - "$d" <<'PY'
import hashlib, json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
from centered_prepare import verify_sources
from centered_inputs import requests
from fluoroscope.reviewer.data import jsonl

d = Path(sys.argv[1])
cases = json.loads(Path("docs/research/centered/cases.json").read_text())
verify_sources(cases, d / "train.parquet")
data = jsonl(requests(cases))
(d / "requests.jsonl").write_bytes(data)
print(hashlib.sha256((d / "sample/draw.json").read_bytes()).hexdigest())
print(hashlib.sha256(data).hexdigest())
PY
```

The expected SHA-256 digests cover the draw and request files in that order.

```text
69964de1313fa1adb2e4932d1a047304dbdf8b0f5572a9a33058eac83997a978
4b30c76492d36b02d39534ba93b56f424e1906bc9b96d48d61d8f7c671a16fde
```

Keep the [training data](https://huggingface.co/datasets/piushorn/arxiv-latex-tables-43k) and review packets private pending release review. The private `artifacts/reviewer/centered-v1/` folder preserves `part1.json` through `part3.json`, `source-qa.md` and the lead's decisions in `select.py`.

## Human review packet

To check the 29 retained comparisons independently, generate the two files below and give the reviewer only `cards.md` and `worksheet.csv`. The cards link to the source versions and show the reported values in source order. Reviewers decide claim truth and eligibility separately. This checks inclusion quality and cannot establish that the screen caught all eligible papers. It cannot turn the pilot into a confirmation.

```bash
uv run --locked python scripts/centered_review.py artifacts/hq/centered-source-check
```

The output directory must be new to protect existing reviews. The first packet was prepared without model responses on 25 December UTC. No human judgments have been entered.
