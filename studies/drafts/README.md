# When three reviewers read the same draft

This local feasibility pilot is complete. All paths below start at the repository root. The pilot asks whether three AI reviewers change their collective judgment when they receive one shared draft or three sampled drafts. Every reviewer still sees the source. The same nine recorded reviews support both comparisons, so the average individual accuracy is identical by construction on a complete grid.

[Read the review brief](review.md) · [Blind feasibility and sizes](results/v2/sizes.json) · [Protocol](protocol.md) · [Log](log.md)

**Completed local pilot.** See the [four-page vector summary](results/v2/pilot.pdf), [full report](results/v2/PILOT.md), [proposed manifests](results/v2/manifest.json), [workflows](results/v2/workflows.csv) and [independent recount](results/v2/independent.json). Across 384 questions and 8,777 model executions, assignment could change the majority probability on 18 of 188 complete TabFact grids and 0 of 183 BoolQ grids. This does not reveal which policy is more accurate. The projected 19.90 hours applies to this Mac and 8-bit MLX only. A separately authorized BF16 evaluation has its own protocol and software outside this pilot.

**This implementation stops after the pilot.** This runner cannot generate on the future bank. The only permitted use of labels after intake is to choose the pooled reader from unaided pilot decisions, after both blind plans and both proposed rosters are recorded. Never pass the pilot files to the reference scorer’s scoring mode. No signed natural-draft or controlled-advice effect belongs in this report.

## Verify the public checkpoint

The [public checker](public_review.py) uses the Python 3.12 standard library. It checks the 53 sealed assets, the v1 archive, disjoint rosters, chronology of size and selection receipts, reader choice from aggregate counts, pilot bounds, nominal sizes, rare-event caps, measured call counts and runtime estimates. The optional rendering step rebuilds the four-page vector report and its 300 dpi PNGs in a new folder using only the published aggregates and Matplotlib. Other renderer versions can produce different bytes.

```bash
python3 studies/drafts/public_review.py
report_dir=$(mktemp -d)
uv run --no-project --python 3.12 --with matplotlib==3.11.2 python studies/drafts/public_review.py --render "$report_dir"
echo "$report_dir"
```

[Anonymous counts](results/v2/anonymous_counts.json) give the number of grids of each type per corpus. Read a key in three rows of three characters. `x` is a missing review. The other two symbols are interchangeable. For each case, [the encoder](recount.py) stores the lexicographically smallest pattern under all permutations of readers, all common permutations of columns and a simultaneous swap of 0 and 1. These transformations preserve the absolute change, the number of varying readers and the width over all missing-value completions. The public checker enumerates the three shared and six distributed assignments on every possible fill of each pattern. It can recover the unsigned planning calculations without the original vote polarity, question order or labels.

These checks establish consistency of the published evidence. Verifying that the counts match the original model responses requires the private cache. The hash commitment is local and precedes the GitHub snapshot. No external certification of the timing is implied.

## Local replay without generation or reference labels

Two tests in the local suite require the original unlabeled input files. In a public-only checkout, use the aggregate checker above. To run the portable subset from `studies/drafts` after installing its dependencies, use `python -m pytest -q tests audits --deselect tests/test_design.py::test_planned_ids_and_split_boundaries --deselect tests/test_preflight.py::test_writer_seeds_unique_in_pilot`.

```bash
bash studies/drafts/run.sh replay
```

Uses the saved local JSON records in `artifacts/reviewer/drafts/runs/` and the separated input cache. It verifies the archived protocol, current seal, hashes, prompts, request order, repairs and repeated token IDs. It reruns each label-free planner, checks the saved selection receipt, directly recounts the assignments and rebuilds or compares the aggregate tables and vector report. The raw cache stays private. The replay checks the recorded unaided selection and its chronology without reopening the key files. It requires the local virtual environment and exact rendering environment. To deploy just the dependencies on a compatible Apple Silicon Mac, use the first two lines below.

```bash
export UV_PROJECT_ENVIRONMENT="$PWD/artifacts/reviewer/drafts/venv"
uv sync --project studies/drafts --locked --python 3.12
bash studies/drafts/run.sh verify
(cd studies/drafts && "$UV_PROJECT_ENVIRONMENT/bin/python" -m pytest -q tests audits)
"$UV_PROJECT_ENVIRONMENT/bin/ruff" check studies/drafts
"$UV_PROJECT_ENVIRONMENT/bin/ruff" format --check studies/drafts
"$UV_PROJECT_ENVIRONMENT/bin/python" studies/drafts/history.py --verify v1
"$UV_PROJECT_ENVIRONMENT/bin/python" studies/drafts/format_trial.py --check
"$UV_PROJECT_ENVIRONMENT/bin/python" studies/drafts/source_check.py
"$UV_PROJECT_ENVIRONMENT/bin/python" studies/drafts/audits/rehearse.py
```

The final command performs a full 384-item rehearsal with a fake backend and invented data in temporary storage. It checks the sequence of label access, runs two complete reporting passes and checks the resulting anonymous counts and cost tables. The real pilot remains separate.

## Packaging for review

For an outside reviewer, use the GitHub link or the **public** archive from a clean committed version. Open `studies/drafts/review.md` first. The public checker works after extraction. The two earlier studies linked as background are available in the repository.

```bash
git archive --format=zip --output="/tmp/draft-pilot-public-$(git rev-parse --short HEAD).zip" HEAD studies/drafts
```

For the investigator only, `artifacts/reviewer/drafts/venv/bin/python studies/drafts/bundle.py` builds a separate **private** replay kit from the local cache. It contains raw model text, pilot prompts, per-question votes and traces, including the failed technical run. Keep this archive local. It excludes answer keys, future inputs, weight files and the virtual environment. The kit refuses to replace an existing archive.

The reference checks can also run directly. Each `.blind.jsonl` contains exactly the identifier, group and 3 × 3 ballot matrix. Never append the references.

```bash
P=artifacts/reviewer/drafts/venv/bin/python
R=studies/drafts/reference/fluoroscope_drafts.py
"$P" "$R" --self-test
"$P" "$R" --plan studies/drafts/results/v2/tabfact.blind.jsonl
"$P" "$R" --plan studies/drafts/results/v2/boolq.blind.jsonl
```

## How collection was run

The following documents the acquisition path, distinct from replay. Use a **separate copy** for an independent rerun. Preserve the frozen study code and pre-inference files including the v1 retirement receipts. Keep the current results, timings and raw folders out of the new run directory. The setup command retrieves public training corpora and model files, verifies them, separates references, converts weights to 8-bit MLX and checks prompt lengths. It reads the labeled training corpora at intake. No hosted models, cloud machines or API keys are used. Results after regeneration can vary across hardware or library builds.

```bash
D=studies/drafts
bash "$D/run.sh" setup
bash "$D/run.sh" verify
bash "$D/run.sh" tiny
artifacts/reviewer/drafts/venv/bin/python "$D/replay.py" --technical
# Inspect the 48-case technical receipt before expanding.
bash "$D/run.sh" rest
bash "$D/run.sh" plan
# Both sized rosters must exist and verify before this one permitted join.
bash "$D/run.sh" choose
bash "$D/run.sh" pooled
bash "$D/run.sh" replay
```

Each stage uses one model at a time, AC and disk checks and a private study lock. A partial stage restarts from its verified item files by repeating the command. A completed stage validates its receipt without running the models again. A failed technical check requires [a recorded diagnosis](diagnosis.py) before expansion. Verified model deferrals remain in the data. A defective implementation requires a fresh cohort. Never edit a failed run in place. Preserve the cohort with its full original seal before a material revision. A later full evaluation requires separate authorization.

## Diagnosing a pause

The two 1% gates test each corpus separately. If a stage stops for incomplete grids, first reproduce the technical audit without references or new inference. The following commands document the initial check. Use `rest` in place of `tiny` at the 384-case gate.

```bash
HF_HUB_OFFLINE=1 artifacts/reviewer/drafts/venv/bin/python studies/drafts/check_formats.py tiny
```

This checks all failed attempts, raw stop IDs, detokenization, request identity, input lengths and the same parser. It requires the original tokenizer files and runs before the single permitted label access. The diagnostic evidence and the review decision are distinct records. An authorized reviewer can preserve genuine deferrals after checking every failure. The [first assessment](results/v2/tiny.diagnosis.json) illustrates the required fields. Reference the serialized stage receipt when enumerating failures using `diagnosis.cases`. A fresh run needs its own review. An AC or disk interruption simply resumes the same stage. Run `interruption.py` with the saved attempt log name before resuming to include an interrupted loop’s timing.

## Evidence trail

- [Original proposal checksums](supplied.sha256), [input and exclusion counts](intake.json), [model revisions](models.json), [upstream identities](upstream.json), [converted model checksums](checksums) and [dependency lock](uv.lock).
- [All-pairs source check](source_check.json) and [residual overlap links](source_links.json). No reference outcomes are required for these checks.
- [First protocol](protocol-v1.md), [archived sealed files](frozen/v1.code.zip), [quarantine](results/v1/quarantine.json), [synthetic format trial](format_trial.json) and [current seal](frozen/v2.json). The failed cohort is excluded from all estimation and planning.
- [Initial timings](results/v2/timing_48.json), [both sizes](results/v2/sizes.json), [unsigned sensitivity checks](results/v2/opportunity.json) and [reader selection](results/v2/choice.json).
- The investigator supplied the design and scorer. Codex implemented the adaptation and conducted the checks. Independent arithmetic means separate code paths. It does not imply third-party review. These are local study records. The existing research log and earlier projects remain unchanged.
