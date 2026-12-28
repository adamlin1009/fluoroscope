# Reproduction and interpretation

[Scientific protocol](../preregistration.md) · [Companion study](../../review_value/preregistration.md) · [How to use a new task](external.md) · [Prior art](precedents.md) · [Disclosure review](privacy.md)

The tools in this directory are separate from the frozen experimental implementation. The recorded outcomes are now sealed and scored. The [public aggregates](../results/) support a fresh build of the manuscript, figures, tables and offline article. You can also [score a new bank](external.md) or reproduce the invented checks without access to the private records.

## Test without outcome access

Run at repository root. Use Python 3.12 and [uv](https://docs.astral.sh/uv/). This does not launch inference or need model weights.

```bash
d=studies/review_or_resample
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
uv run --project "$d" --locked --python 3.12 python -m pytest "$d/publication" -q
uv run --project "$d" --locked --python 3.12 python -m studies.review_or_resample.publication.cautions
```

The tests include a small synthetic bank exercising the production dispatch interface with mock models, the join barrier, routing, numerical ledgers, figures, tables and the public release boundary. The browser part runs if Playwright's Chromium is present. To include the acquisition and predictor tests and the CPU checks for the worker, use the following command. It may download PyTorch. This version excludes six checks that require the exact tokenizers used in the study.

```bash
uv run --project "$d" --locked --python 3.12 --with torch==2.15.0 \
  python -m pytest -q "$d/tests" studies/review_value/tests "$d/publication" \
  --deselect "$d/tests/test_acquisition.py::test_transport"
```

For the full suite, use a complete, clean clone. The [fixture builder](transport.py) copies the committed Git HEAD into a temporary directory. It downloads public tokenizer and configuration files at the recorded revisions without a Hub token. It reconstructs the original MLX tokenizer metadata, including the Qwen and Mistral tool parsers, verifies all six sets of hashes, then runs the tests offline. It leaves the acquisition directories alone. The Hub cache retains public files. Drop `--fetch` to use only cached assets or drop `--all` to run just the six prompt checks.

```bash
uv run --project "$d" --locked --python 3.12 --with torch==2.15.0 \
  python -m studies.review_or_resample.publication.transport --fetch --all
```

## Verify the published evidence

From the root with plain Python 3.12, verify the numerical inputs and outputs. There are no model calls.

```bash
python3 -m studies.review_or_resample.publication.provenance
python3 -m studies.review_or_resample.publication.technical
python3 -m studies.review_or_resample.publication.checks
python3 -m studies.review_or_resample.publication.replication
python3 -m studies.review_or_resample.publication.counts
python3 -m studies.review_or_resample.publication.loss
```

The first program checks the 154 committed files against the pre-inference Git tree. It counts unique inputs, enforces that all three worlds of a synthetic group travel together, matches the fitted files and planned starting slots to the forecast receipt, and follows both writer receipts to the joint seal. It checks commit ancestry independently of any timestamps. This requires a full clone. For an archive with all the study files, add `--without-git` to verify the local digests and declared times only. Use `--stage forecasts` or `--stage joint` to stop at an earlier gate. None of these checks establishes the actual time a private file was first available.

The second program reconciles all eight production jobs. It verifies scheduled opportunities including skipped requests and repeat checks, compares signatures on the public summaries, totals generation and price, and checks the completeness flags. It does not inspect the model outputs. The third checks both signed differences from arm totals and compares the primary intervals with independent recounts. The fourth program checks the [four direct Qwen comparisons](earlier.json) against published tables from the earlier study. It requires the original aggregate CSVs in `studies/draft_eval/report/tables`. None has the data needed to re-run the source bootstrap. See [what can be verified](privacy.md).

After installing [Tectonic](https://tectonic-typesetting.github.io/) for the paper, this command renders the PDF, vector figures, offline website and table exports to a fresh directory. Use `TECTONIC=/path/to/tectonic` if needed. Version 0.17.0 was used for development. Tectonic may fetch TeX packages on first use. Use `--cached` with populated caches and `UV_OFFLINE=1` to avoid network access. Without Tectonic, pass `--without-paper` to regenerate the analyses and typesetting sources while omitting the manuscript PDF.

```bash
bash studies/review_or_resample/publication/reproduce.sh --png
```

This includes 300-dpi raster copies of the vector plots. Omit `--png` for vectors only. Use `--out path/to/fresh-directory` to choose the destination and `--cached` to require a populated TeX cache. With `--without-paper` the builder skips Tectonic, leaves out the PDF links and still supplies the typesetting source. Open `index.html` directly in the output directory. The comparison tables work offline. Copying only the HTML file preserves the interactive charts but breaks local file links. Verify the delivered directory from inside it with `shasum -a 256 -c SHA256SUMS`.

## Tracing a result

- [Evidence](evidence.py) checks hashes for the registered aggregate families. Sources live in the two studies' `results` directories. Read XZ files with `lzma.open(path,"rt")` followed by `json.load`. Aggregates preserve full denominators. Calibration cells and exact histograms have [disclosure limits](privacy.md).
- [Measurements](measures.txt) maps numerical references in both result narratives to the same JSON fields. [Trace](trace.py) resolves these fields and emits `reported_numbers.csv` with the transformations and digests. [Manuscript](manuscript.py) creates additional data-driven tables. [Dictionary](dictionary.md) explains denominators and units. The paper and website show selected contrasts. Use the machine-readable reports for every prespecified arm.
- [Implementation checks](validation) are an independent calculation on invented data for the portable tool. The principal analysis has a separate [integer replay](../recount.py), [quota recalculation](../../review_value/audit_routing.py) and [payment and request ledger](../policy_cost.py).
- [Denominators](counts.py) verifies the unweighted counts used to describe support for the allocation contrast. [Loss sensitivity](loss.md) records a separate post-outcome analysis of the cost of deferrals. [Code](loss.py) verifies its endpoints against the original contrasts.
- [Sensitivity](diagnostics.md) adds an exploratory contrast specified during generation. [Constructed counterexamples](cautions.md) document why neither observed overlap nor conditional resampling should be overinterpreted.

Do not treat a hash match on summaries as independent verification of the labels. Private archives are required for exact replay, including the source-level draws. The [full execution record](../protocol/execution.md) explains the distinction between the frozen research run, freely reusable arithmetic and prospective work with new inputs. Do not use a new run to overwrite a missing or malformed response.

## Preparing an arXiv upload

Use the source bundle from this checkout, which includes the [manuscript corrections](../../../docs/research/closeout.md#manuscript-corrections) and the earlier [reader prompt correction](../../../docs/research/closeout.md#reader-prompt-correction). From the repository root, with Python 3.12 and TeX Live 2025 (`xelatex`, `bibtex` and the Libertine fonts) on the path, choose an empty output directory.

```bash
python3 -m studies.review_or_resample.publication.arxiv \
  studies/review_or_resample/report/source.zip artifacts/reviewer/arxiv-submission
```

The [packager](arxiv.py) builds the bibliography, makes the eleven figure paths explicit and compiles the extracted upload in a clean directory. Only `review-or-resample-arxiv.zip` goes to arXiv. Use `metadata.txt` for the form and compare the server proof with `preview.pdf`. The command makes no submission.

## Preparing a review copy

After the report sources and aggregate receipts have been committed, build a separate ZIP for a reader who needs the numerical evidence and analysis code without project branding. Choose an unused local path outside the checkout. The command uses a full checkout with complete history for the receipt check.

```bash
uv run --project studies/review_or_resample --locked --python 3.12 \
  python -m studies.review_or_resample.publication.supplement /path/to/new-review-package.zip
```

The [builder](supplement.py) only reads named public files from Git, compares them with the working tree and omits author-facing links. The package includes the original statistical code, fitted rankers, synthetic test suite and article build. It excludes the cloud runner and Git history. All scoring and fitting files retain their original bytes. Reading copies of the two preregistrations and estimands are included. The builder replaces the public bylines and PDF author metadata with a neutral label. It also adjusts project labels, the article footer and links to files omitted from the kit. The public paper and distinctive results remain discoverable, so this cannot promise anonymity. Check the applicable venue rules and the final archive before any external distribution. No submission is automated.
