"""Local paths and preflight checks. Only the isolated post-seal join reads keys."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PILOT = HERE.parent / "drafts"
sys.path.insert(0, str(PILOT))

from common import BASE, MODELS, TASKS, digest, json_read, records, sha
from seal import check

WORK = BASE.parent / "draft_eval"
P = PILOT / "results/v2"
SIZES = {"tabfact": 1700, "boolq": 1200}
SEAL = "c0d814b9bcac922bfec296c639d45ec5faaa2ff3a3ec6489d3c16909efada8b2"
PROPOSAL = "a92812aa966818af08d7558cfb05be2e65dde636"


def must(ok, message):
    if not ok:
        raise ValueError(message)


def pilot_lock():
    m = json_read(P / "manifest.json")
    must(check() == m["seal"] == SEAL, "Changed pilot seal")
    must(m["pooled_reader"] == "gemma" and m["seed"] == 20261226, "Selection mismatch")
    for f, key in (("choice.json", "choice_sha256"), ("sizes.json", "sizes_sha256")):
        must(digest(P / f) == m[key], "Receipt changed")
    s = json_read(P / "sizes.json")
    c = json_read(P / "choice.json")
    must(c["selected"] == "gemma" and c["sizes_sha256"] == m["sizes_sha256"], "Selection")
    must(s["recorded_before_label_access"] < m["selection_opened_at"] <= c["selected_at"], "Order")
    for t in TASKS:
        h = digest(P / (t + ".proposed.jsonl"))
        must(h == s["results"][t]["roster_checksum"] == m["tasks"][t]["sha256"], "Roster")
    return m


def models():
    pilot_lock()
    revisions = json_read(PILOT / "models.json")
    env = json_read(P / "environment.json")
    spec = {}
    for name in MODELS:
        original = json_read(PILOT / "checksums" / (name + ".json"))
        must([original["base"], original["revision"]] == revisions[name], "Changed checkpoint")
        tokenizer = {
            k: v
            for k, v in original["mlx_files"].items()
            if k.endswith((".json", ".jinja", ".model", ".txt"))
            and not k.startswith("model-")
            and "safetensors" not in k
        }
        spec[name] = {
            "repo": original["base"],
            "revision": original["revision"],
            "inputs": original["inputs"],
            "tokenizer": tokenizer,
            "stop": env[name]["stop"],
        }
    return spec


def sources(part):
    """Reconstruct only fresh or retained technical rows from verified blind inputs."""
    must(part in ("bridge", "evaluation"), "Unknown cohort")
    pilot_lock()
    assigned = json_read(PILOT / "intake.json")["splits"]
    bank = "pilot-1" if part == "bridge" else "future"
    by_task = {}
    seen = set()
    for t in TASKS:
        f = bank + "/" + t + ".jsonl"
        path = BASE / "inputs" / f
        roster = PILOT / "rosters" / f
        info = assigned[f]
        must(
            digest(path) == info["inputs_sha256"] and digest(roster) == info["roster_sha256"],
            "Input hash",
        )
        size = 24 if part == "bridge" else SIZES[t]
        entries = list(records(roster))[:size]
        if part == "evaluation":
            must(entries == list(records(P / (t + ".proposed.jsonl"))), "Wrong assignment")
        rows = []
        for item, r in zip(entries, list(records(path))[:size], strict=True):
            must(set(r) == {"task", "task_sha256", "id", "uri", "group"}, "Unexpected input fields")
            must(
                {k: r[k] for k in ("id", "group", "task_sha256")} == item
                and sha(r["task"]) == r["task_sha256"],
                "Input mismatch",
            )
            must(r["id"] not in seen and r["group"] not in seen, "Duplicate source")
            seen.update((r["id"], r["group"]))
            rows.append({k: r[k] for k in ("id", "task", "group")})
        must(len(rows) == size, "Missing cases")
        by_task[t] = rows
    return by_task


def deployment_code():
    files = [
        HERE / x
        for x in ("device.py", "wire.py", "cuda_nucleus.py", "nucleus.py", "platform_jobs.py")
    ]
    files += [PILOT / x for x in ("common.py", "prompts.py", "formatting.py", "roster.py")]
    return files


def deployed_hashes():
    return {p.name: digest(p) for p in deployment_code()}
