# How to verify or reuse these experiments

[Public commands](publication/README.md) · [Study 1](preregistration.md) · [Study 2](../review_value/preregistration.md) · [Port to a new task](publication/external.md)

There are three separate uses of this repository. A reviewer can check reported numbers without any model. An investigator can evaluate the two decisions on a new binary task. A custodian of the private archives can re-run the entire statistical calculation. The last use requires materials deliberately excluded from public release.

## Public checks

A full clone is useful for confirming the order of the commitments. The first three commands below require only Git and Python 3.12. The build uses [uv](https://docs.astral.sh/uv/) and [Tectonic](https://tectonic-typesetting.github.io/). For an initial build without a LaTeX installation add `--without-paper`. The script uses the small study-specific lockfile.

```bash
python3 -m studies.review_or_resample.publication.provenance
python3 -m studies.review_or_resample.publication.technical
python3 -m studies.review_or_resample.publication.checks
bash studies/review_or_resample/publication/reproduce.sh
```

The commands check the content locks, trace and quota summaries, reproduce the primary point estimates from sufficient totals and rebuild tables, figures and the article. They neither download model weights nor transmit data to a provider. The detailed [step-by-step guide](publication/README.md) covers tests, offline use and traceability to specific aggregate fields. The [independent frequency replay](public_check.md) describes the format for a histogram that we ultimately **withheld** for [disclosure reasons](publication/privacy.md). The public standard-error calculation replaces that download. Neither a commit nor a digest independently establishes the moment of access to the underlying observations.

## Independent data

The [new-task command](publication/external.md) accepts existing writer and reader generations. It fixes the scoring variables before reading the review outcomes or the key. Its invented example requires no inference. On real data predeclare the populations, prompts, sampling, treatment of omissions, model versions and traffic assumptions separately. A result for one new task has different weights from either original primary comparison.

| Needed for an independent collection | Where to look |
|---|---|
| Raw releases, expected versions, rights and exclusions | [TabFact and BoolQ](sources/reserve.md), [SEM-TAB-FACTS](sources/semtab.md), [SciTail](sources/scitail.md), [RuleTaker](sources/ruletaker.md), [Stints](sources/stints.md) |
| Model revisions and resource envelope | [Dispatch plan](protocol/execution.md), [checkpoints](models), [earlier model registry](../drafts/models.json), [benchmark](checks/benchmark.json) |
| Queries and vote interface | [Prompt templates](../drafts/prompts.py), [parsing](../drafts/formatting.py), [advice and correction](engine/slot_wire.py), [seeds and slot permutation](engine/scheduling.py) |
| Decision policies and inference unit | [Reviewing split votes](estimands.md), [choosing cases to review](../review_value/estimands.md), [model calls and estimated price](costs.md) |
| Supervision and implementation | [Development and fitted scores](../review_value/development.md), [scoring interface](../review_value/predictor/runtime.py), [independent quota calculation](../review_value/audit_routing.py) |
| Other evidence | [Representation replay](../review_value/whitebox/reproduction.md), [annotation](../review_value/human/README.md), [future paid study](../review_value/frontier.md) |

The pilot, development responses, overlap screens and distributional shift matter. Fresh downloads do not confer access to earlier private screens or permit exact reconstruction of every exclusion and generated vote. Recovering missing archive files by drawing replacement answers would change the sample. Give an independent collection its own name, permissions, receipts and analysis history.

## Custodial replay of the signed join

Use an isolated working copy of the same code, the original private archive and the exact host in [the lock](manifests/commitment.json). The Python version for numerical verification was 3.12.2. Use these commands at repository root. Restrict the local archive to the operator.

```bash
set -eu
umask 077
X=studies/review_or_resample
V=studies/review_value
G="$X/engine"
C="$PWD/artifacts/reviewer/expansion"
export UV_PROJECT_ENVIRONMENT="$C/venv"
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PY="$UV_PROJECT_ENVIRONMENT/bin/python"
"$PY" "$G/commitment.py" offline
"$PY" -m studies.review_or_resample.publication.disclosure
"$PY" -m studies.review_or_resample.publication.raw_recount
"$PY" -m studies.review_or_resample.publication.diagnostics
"$PY" -m studies.review_or_resample.publication.checks
```

Use `uv sync --project "$X" --locked --python 3.12.2` to provision an absent environment. The offline identity gate requires the original platform and versions. Differences can arise on other numerical libraries. Do not mask them by altering the gate. Original outputs are written once. Repeating the computation compares existing saved outputs with recomputed content and refuses discrepancies. Preserve the original files if an error occurs. The initial construction of the publication-only arm receipt used `publication.checks --record`. The compute snapshot used `publication.compute --record` from an existing private ledger. These receipts are checked into the release and should not be replaced by later billing measurements.

The disclosure entry point verifies the study identity and reads the **already released join**. It calls the registered estimators and separate recounts, preserves the complete unabridged statistics and exports the public subset. Do not use the unfiltered estimator as the publishing command. The separate [raw recount](publication/raw_recount.py) checks every projected field used for the two main decisions against the received banks. It independently derives slot identities, natural and constrained votes, forecast linkage and structural omissions. It trusts prior decoding and context checks. It does not refit scores or determine the truth of a reference. The companion diagnostics check three extra action contrasts that were specified during acquisition. They are exploratory. None of these steps calls `release.join`, launches a job or opens a case-level key.

| Local directory under `artifacts/reviewer/expansion` | Role |
|---|---|
| `private/population` | Task inputs, group links and the mapping of each synthetic anchor to its two worlds |
| `private/evaluation`, `private/probe` | Per-model compressed responses, attempt metadata, immutable block receipts and independent host verification |
| `private/forecasts` | Eligible start scores and timing before any downstream reader or perturbation |
| `private/projection` | Original verdict arrays, control pairs, constrained sensitivities, costs and scores before joining |
| `private/joined` | Local release marker, scored records, synthetic role mapping and private frequency replay |
| `private/unabridged` | Full reports before disclosure controls, with a digest of the manifest in the public record |
| `ledger` | Application-level costs, reservations and meter snapshots, including unsuccessful attempts |

## Order of operations for the original collection

This sequence describes history. It is **not a command to repeat inference**. It requires permission to use the assets and a separate spending decision for any future collection.

1. Fit and archive the two score functions on the old scored Qwen development data. In parallel run the six source adapters, quarantine previously screened and linked examples, check context budgets and run unrelated transport fixtures on all six models. Select the largest affordable tier. The selection used `engine/population.py --tier 100`, followed by `engine/scheduling.py`.
2. Record both protocols and test the joint implementation before the first prediction. Push that checkpoint, add `engine/commitment.py lock` and push again. The lock binds the host, registered files, population, references by digest only, model environment and estimator seeds.
3. Run `engine/acquire.py evaluation qwen olmo`. Verify the complete banks. Run `engine/forecast.py` and push the forecast digests. The only start available to these forecasts consists of slots zero through two. Readers and alternate-prompt jobs require that release.
4. Run `engine/acquire.py evaluation llama gemma mistral phi` and `engine/acquire.py probe qwen olmo`. The remote jobs use only the approved packets. The local `--mode verify` path checks an existing completed bank and authenticates public Git history against the remote. It requires the original tokenizer assets. A partial receipt is insufficient.
5. Run `engine/prejoin.py`, resolve every technical flag without consulting outcomes, and publish the joint prediction receipt and decision. `engine/release.py` is the one-time local reference join. Its working inputs include selected evaluation references only. Keep the older pilot closed. All later reproduction starts from the signed join above.

The primary evaluations share an acquisition. There is one five-task result about extra samples and one three-task transfer result about a fixed review quota. All intervals condition on these trained weights, recorded outputs and task sets. They do not characterize repeated fine-tuning, new model families, future benchmark releases or disagreements among human annotators.
