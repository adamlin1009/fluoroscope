# EA1 · Reproduction and scope of verification

Run from the repository root. The default command uses only aggregate tables and synthetic cases. Each mode writes the two PDF/PNG pairs to `artifacts/reviewer/bridge_audit/rendered/`. The [tracked figures](results/figures/) and raw records are never overwritten by this script.

```bash
bash studies/escalation_audit/rebuild.sh --aggregates
```

Uses the existing X1 Python 3.12 environment, or [its lockfile](../review_or_resample/uv.lock) with the offline uv cache. The measured environment was Python 3.12.2, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2 and pytest 9.2.0, Apple Silicon, one numerical-library thread. On a new machine with network access the optional preparation below installs the locked dependencies. The fetch command is the only study command that downloads data. It requests only six pinned public files without credentials or provider SDKs.

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/artifacts/reviewer/bridge_audit/offline-venv"
uv sync --project studies/review_or_resample --frozen
"$UV_PROJECT_ENVIRONMENT/bin/python" -B -m studies.escalation_audit.fetch --public-download
bash studies/escalation_audit/rebuild.sh --public
```

| Mode | What it checks |
|---|---|
| `--aggregates` | Frozen configuration, all table manifests, focused tests, synthetic proofs, reported gate arithmetic, plot inputs and rendering. Cannot verify observations. |
| `--public` | Adds six Git object checks, source hashes, chronological development refit, two public pilots, simulations, transfer, both additional six-role rosters, exploratory extensions, statistical and pricing checks and independent scalar recounts. Rebuilds all public rows and compares them in memory. |
| `--check` | Same as public, plus the **already scored** X1 common-role rows and resource traces. Verifies all aggregate CSVs against the rebuild and all manifests. Requires local access to the four files below. |
| `--package` | Separate opt-in for the supplied pilot bundle. Checks all nine SHA-256 digests before executing the reviewed scripts in isolation. Compares both seeded JSON outputs byte for byte and runs the independent scalar recount. No external source files needed. |

The main audit calls no model interface. Its simple Git-object verification and exact program-output checks guard against accidental changes. Locks and CSV manifests are platform-specific bitwise checks. A different floating-point environment may fail strictly. Inspect the first difference and preserve the original tables. Never regenerate a lock in response to a discrepancy. Figure metadata and fonts can vary independently of the plotted values.

## Investigator-only inputs

Keep the following under `artifacts/reviewer/`, outside version control.

* `expansion/private/joined/release.json` and `decisions.jsonl`, `expansion/private/population/links.json` and `roster.jsonl`. [Checks](../draft_visibility/archive.py) against the original join receipt and selected roster precede reading the existing X1 bank. Use only the five published tasks and their four distinct unaided responses. No pilot, unfinished evaluation or human annotation returns.
* For `--package` only, place the original nine [pinned files](package.json) in `bridge_audit/Bridge_Audit/`. Archive SHA-256 is in [plan.md](plan.md). The original generator needs a second environment with NumPy 2.3.5. If missing, create that environment once with the following commands.

```bash
uv venv --python 3.12 artifacts/reviewer/bridge_audit/venv
uv pip install --python artifacts/reviewer/bridge_audit/venv/bin/python numpy==2.3.5
bash studies/escalation_audit/rebuild.sh --package
bash studies/escalation_audit/rebuild.sh --check
```

The 10,000 pilot shuffles used seeds 731310 and 731311 respectively. For independent verification see [the pilot audit](reviews/recount.md), [scalar public recount](reviews/turnover.md), [mask and statistical checks](reviews/validation.md), [completion rerun](reviews/early_recount.md) and [fixed-batch checks](reviews/coin_referee.md). The [two-shared-voter control](shared.md) is an exploratory check added at close. Its two aggregate tables require the same four X1 files for row-level verification. The two pilots and all other public analyses can be recomputed without the investigator bundle, except verification of the investigator's exact scripts and reports.

## Audit trail

* `2a43a5c` logged the known pilot and specified a threshold. `0b8749f` fixed assessment eligibility and role sets before download. `c50fb64` and `b7ff814` recorded pilot and mathematical checks. `d2ee661` fixed [the protocol](contest.md) and [numerical choices](frozen.json) before computing transfer effects.
* `3d30981` preserves the initial replay. `9cadd79` fixes a one-group arithmetic loss in 41 secondary quota records and an interval endpoint at the support boundary. The fitted and paired headline rows were unaffected. [Numerical review](reviews/validation.md). Sizing was deterministic. Three assessment seed integers overlap development simulation integers. These replays use different populations and draws, but should not be represented as statistically independent studies.
* `655a3e8` and the [research log](../../docs/research/log.md) distinguish subsequent analyses from that lock. `1589624`, `360725e`, `02016af`, `2aaf101` and `9f009c6` record the extensions, protection, conditional sizing, charts and final stress tests. `72fb954` compares conditional completion with a stronger shared-pair control, with the same assignment lottery for all three methods. The prospective design is an unexecuted proposal. No changes to PA1 or other completed protocols.

## Provenance

Public records come from Yizheng Huang, Wenjun Zeng, Aditi Kumaresan and Zi Wang, *ProEval*, Google DeepMind, 2026, [revision 2b8fbcf](https://github.com/google-deepmind/proeval/tree/2b8fbcfb1a8262c1acccb10fa1f2d4707a2d2296/data). Copyright 2026 DeepMind Technologies Limited. See [attribution, exceptions and license terms](https://github.com/google-deepmind/proeval/blob/2b8fbcfb1a8262c1acccb10fa1f2d4707a2d2296/data/README.md#license) and [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original benchmarks include StrategyQA (Geva et al., Elad Segal © 2021), MMLU (Hendrycks et al., Dan Hendrycks © 2020), GSM8K (Cobbe et al.), SVAMP (Patel et al.), GQA (Hudson and Manning) and Jigsaw. This repository records aggregate transformations and code only. No questions, model responses, answer keys or comment text are redistributed here.

[Parsing](bank.py) canonicalizes the supplied predictions, marks invalid votes, assigns roles, links source variants, and builds a reference-independent codebook before adding ground truths. Correctness is operational agreement with the specified task key. The hosted solvers were not run as live oversight agents. The simulator can see the full public records to validate estimators. [Feedback objects](feedback.py) expose only permitted fields to the regular policy estimators. Mask tests verify the distinction. This is software isolation in a retrospective replay. The shadow trial would require separate custody.

The investigator supplied the question, pilot data and derivation. Codex implemented and ran EA1 with separate AI reviewers and independent implementations. Roundtable gave two [summary-only](reviews/design.md) [critiques](reviews/interpretation.md). The results are computational checks on reused data, without independent human adjudication, human peer review, external replication or independent data collection.
