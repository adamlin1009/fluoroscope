# PA1 · Reproduction and provenance

Run from the repository root under Python 3.12.

```bash
bash studies/pairwise_audit/rebuild.sh
```

The command runs the focused tests, reconstructs the checks and analysis, and renders vector PDFs and 300-dpi PNGs. Use `--check` to compare to existing results and `--public` to verify the aggregate package and redraw from the tables without private inputs. The latter cannot verify the underlying model responses. The script uses the existing X1 environment or the [X1 frozen lock](../review_or_resample/uv.lock) with an offline uv cache. On a new machine with network access, prepare that environment once if necessary.

```bash
UV_PROJECT_ENVIRONMENT="$PWD/artifacts/reviewer/panel_audit/offline-venv" \
  uv sync --project studies/review_or_resample --frozen
bash studies/pairwise_audit/rebuild.sh --public
```

## Inputs kept out of Git

| Below `artifacts/reviewer/` | Role |
|---|---|
| `expansion/private/joined/{release.json,decisions.jsonl}` | X1 response archive and receipt |
| `expansion/private/population/{roster.jsonl,links.json}` | Source components, weighting, eligibility |
| `draft_eval/private/joined/{tabfact,boolq}.jsonl` | Earlier scored history only |
| `panel_audit/Fluoroscope_Panel_Audit/{check_design.py,verified_output.txt}` | Optional pinned supplied implementation and stdout for exact comparison |

No blinded pilot labels, annotation returns, training, inference or provider credentials enter the rebuild. Missing private releases cannot be reconstructed from aggregate results. The owner must retain those releases for a row-level audit. Links and receipts are checked by the previous studies' loaders. Run the public check separately.

## What was verified

- Initial tree `ec98d7b`. [Decision](plan.md) `600e5c6`, independent census before reference `961ed84`, raw recount and estimator `b2cb9dc`, sensitivity design `60b2010`, first full outputs `bd770da`. [Disjoint repeat plan](repeat_plan.md) `1dfa90e` before `a887b2c`. Supplemental checks `dc63cd1` and `c4cc5a9`. The underlying DV1 archive loader dates to `32175ed`, X1 to `587f454` and earlier scored evaluations to `6ef992e`.
- The [finite calculation](design.py) and [independent check](reviews/direct.py) cover 512 complete and 19,683 potentially incomplete binary grids. The [manifest](results/verification.json) records table hashes, 11,088 compared fields (475 undefined matches), 9,205 integer checks and 960 cost checks. [Repeat recount](reviews/disjoint.py) and [independent bounds](reviews/validate_limits.py) use separate code paths.
- Main paired resampling uses 10,000 replicates with seed 731301. An independent 10,000 draws at 1731301 gave a wrong-unanimity interval of [−0.625, +1.182] per 1,000 splits. Retain the original seeded interval. The difference illustrates simulation noise near an uncertain endpoint.
- A Git archive of `c4cc5a9` with the existing isolated dependency environment passed the public rebuild and the private `--check` with only the six required files linked. Local wall time 40.67 seconds including 27 tests, analysis 34.08 seconds, maximum resident set 1,922,400,256 bytes, zero swaps as reported by the process monitor. The original package was checked separately. The historical dollar projections are scenarios, not expenditure on this audit.

The investigator supplied the design and reference. Codex implemented the local study, with independent code, theory and statistics checks and two summary-only [Roundtable reviews](reviews/interpretation.md). All judgments in the model archive predate this exercise. No human findings are represented.
