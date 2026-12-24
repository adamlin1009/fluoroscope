# What have independent reviews changed?

At the December 24 UTC reset, the [ledger](ledger.csv) through the Forward review contained **27 decisions** with a recorded first critic and three independent opening responses. These account for 81 reviewer calls. We excluded the earlier retrospective entry because no first critic was designated. This accounting predates the LayoutWorkflow review.

| Who was credited with a decision change? | Decisions |
| --- | ---: |
| Only the designated critic | 5 |
| Only one or both of the other reviewers | 8 |
| The designated critic and at least one other reviewer | 9 |
| Nobody | 5 |

The median elapsed round was 277 seconds. Adding the recorded concurrent round times once per decision gives 8,675 seconds (2 h 24 min 35 s). Fourteen rounds lasted longer than the recent [layout worker](../layout/results/summary.json) at 264.41 seconds. Reviewer latency and GPU execution are different resources. Review can overlap other work.

A change is the lead's recorded judgment. It may be an improvement to reporting, a different proposed experiment, or a reason to stop. Two credits can reflect the same issue. No untreated control tells us what a solo lead would have caught. There is also no record here of the scientific opportunities lost to delay. Neither a causal return on time nor a ranking of models follows.

## Reproduce the accounting

Run from the repository root. The pinned snapshot excludes later reviews.

```bash
python3 - <<'PY'
from collections import Counter, defaultdict
from csv import DictReader
from statistics import median
from subprocess import check_output

text = check_output(["git", "show", "886f5d9:docs/research/reviews/ledger.csv"], text=True)
groups = defaultdict(list)
for r in DictReader(text.splitlines()):
    if r["preselected_critic"]:
        groups[r["decision_id"]].append(r)
changes, seconds = Counter(), []
for group in groups.values():
    assert len(group) == 3 and {r["stage"] for r in group} == {"opening"}
    assert {r["reviewer"] for r in group} == {"Claude", "Gemini", "Codex"}
    first, = {r["preselected_critic"] for r in group}
    yes = {r["reviewer"] for r in group if r["changed_decision"] == "yes"}
    changes[first in yes, bool(yes - {first})] += 1
    duration, = [float(r["round_wall_seconds"]) for r in group if r["round_wall_seconds"]]
    seconds.append(duration)
print(len(groups), sum(int(r["calls"]) for g in groups.values() for r in g))
print(changes, median(seconds), sum(seconds), sum(t > 264.41 for t in seconds))
PY
```
