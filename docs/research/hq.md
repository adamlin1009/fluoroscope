# Development workspace and runner

**Historical workspace guide.** The [investigation is complete](closeout.md). Workspace, runner and package names below describe the original environment. These procedures are outside the public reproduction path.

Read [decisions](decisions.md), [claims](claims.md), [hypotheses](hypotheses.md) and the latest [log](log.md) entry at handoff. The investigator sets direction. Lead Codex coordinates the work. The [original result](comparison/results.md) is now observed. Preserve the archive and keep any future confirmatory data separate. The paper is deferred.

## Open the workspace

Use macOS, cmux, Homebrew tmux, Python 3.12+ and uv. From the project root inside cmux, run `uv sync --locked` once. In cmux 0.x the first setup can adopt a single-pane Codex workspace with `python3 scripts/hq.py up --here`. Repeat `python3 scripts/hq.py up` to create missing workspaces and ensure the persistent session exists. Existing names are left alone. A newly created HQ provides a terminal for `codex resume`. No assistant is automatically started.

**cmux 2 Nightly.** Use the imported five-workspace layout. Here `python3 scripts/hq.py up` checks for one workspace of each name and verifies the runner and worktree. It leaves the layout intact. The runner uses tmux directly on the same socket as cmux 0.x. Use `tmux -S "$HOME/.cmux/local-tmux/server.sock" list-sessions` to inspect it. If a pane restores scrollback only, use the dashboard commands below or `python3 scripts/hq.py attach` in Persistent runner. Keep the metrics relay enabled in just one app. If Lead Codex reports an open conversation elsewhere, exit the old Codex client and retry in Nightly to keep the same thread.

| Workspace | Purpose |
| --- | --- |
| 01 · Fluoroscope HQ | Lead Codex, pending decision from `decisions.md`, working tree, diff statistics and latest log entry. |
| 02 · Experiments | Persistent runner, local memory, power, disk, job budget, output and phase progress. |
| 03 · Independent Review | [Review rules](reviews/README.md), Claude design critique, fresh Codex audit and separate numerical reproduction. |
| 04 · Literature | Gemini review of supplied excerpts, [reading notes](literature.md) and the reference paper in a browser. Verify references in the originals. |
| 05 · Engineering | Sibling worktree `../fluoroscope-engineering` on `engineering/fluoroscope-hq` with separate tests and virtual environment. |

The engineering branch initially reflects the committed HEAD. Uncommitted research and ignored artifacts remain in the main checkout. Run `uv sync --locked` inside a fresh worktree. Integrate reviewed changes deliberately. Avoid editing the running experiment's source. The reviewer stations preview locally until explicitly sent. They receive only supplied material. See [roles and commands](reviews/roles.md).

The local layout presets are listed by `cmux layout list`. If only a panel is missing, run `python3 scripts/hq_panel.py status`, `changes` or `resources` in that terminal. Run `FLUOROSCOPE_WORKSPACE="$CMUX_WORKSPACE_ID" python3 scripts/hq_panel.py metrics` in the Experiments workspace for the live log and sidebar relay. Use one relay. Ctrl-C in a dashboard stops that view only.

## Replay recent development comparisons

The [six judge audits](audits.md) rebuild with `UV_OFFLINE=1 bash scripts/replay_audits.sh` after syncing. See the [research assessment](assessment.md) and [pending review](reviews/selection/README.md) before launching new work.

Run `bash scripts/replay_panel.sh` for the training-sentence crossover, wording, column-order, averaging, wording transfer, two-name reversal and evidence swap studies. It checks the public arithmetic and produces fresh plots without model access. [Verification limits](ensemble/README.md#public-replay)

## Run a job

For remote GPU work see [the detached Modal runner](crossover/README.md). Its status and receipts are separate from the local runner.

Record the hypothesis, immutable input identities, plan, stopping rule, expected cost and approval in the log before substantive work. Check power, disk, memory, other training processes and checkpoint recovery. Reserve the Mac for one substantial MPS job at a time. Ask the investigator before overnight work, the full comparison or rental. The first command below submits a safe CPU reproduction from saved development outputs. The second inspects the latest status.

```bash
python3 scripts/hq.py run --name Dev-replay --minutes 3 -- bash scripts/hq_replay.sh
python3 scripts/hq_panel.py metrics --once
```

The replay regenerates the R3–R9 and matched tag analyses and plots in fresh directories. It compares compact results byte for byte, including R4 influence, the R5 neutral offset, the R6 score-scale check, the R7 paired intervals and the original pilot floor check. R5 through R9 and the matched tag pilot must match their saved inventories. When the private archives are available it also verifies the raw placebo scores, R5 fits, R6 prediction links, method labels, cue assignments, R7 exchanges, paired R8 format and R9 verb effects and the matched tag pilot's raw contrasts and intervals. A compact-only checkout reports which raw checks were skipped. Reproducing training requires a separate run.

- Replace the command after `--` with the approved foreground command. Submission returns on the first job heartbeat. Check the final state and return code in `artifacts/hq/status.json` before relying on results. Each run preserves read-only start, output and result files under `artifacts/hq/runs/`. Use versioned experiment directories for prompts, code, identities and checkpoints. Back up independently. File permissions alone do not ensure archival integrity.
- `--minutes N` is a soft wall-time budget. It never kills a fit. `--delay-minutes N` before `--` reserves the sole slot until a specified delay expires. It starts the approved command automatically, so freeze its inputs and check power first. No implicit queue. Cancel a reservation or stop the foreground job with Ctrl-C in its tmux window. The lock covers jobs launched through this runner only.
- `--steps N` gives a verified step denominator per fit. After two observed training milestones, the estimate extrapolates within that fit. A custom job may print `HQ_PROGRESS 3/8 Scoring` on its own line. Otherwise a phase can have unknown progress. Memory readings describe the system. R4 driver allocation and throughput are labeled historical.
- Submit only non-sensitive commands and output. Arguments and combined output are journaled. Keep secrets out of both. The runner filters four known environment values but cannot recognize every secret. A detached server may have a different environment from the lead terminal.
- `cmux local-tmux status fluoroscope-runner --json` checks the session. `python3 scripts/hq.py attach` reconnects in a terminal. Detach with Ctrl-B then D. The session can survive closing cmux. Sleep suspends computation and reboot requires checkpoint recovery. Sidebar updates and notifications require the metrics panel. A stale heartbeat warrants checking the session and saved outputs before resubmitting.

Use [limitations](limitations.md), [negative results](negative-results.md) and [review ledger](reviews/ledger.csv) to preserve what changed the interpretation and what failed. Record costs and dissent even when the plan stays unchanged.
