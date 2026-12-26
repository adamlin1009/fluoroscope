"""Public binary histories and target-independent split construction."""

import json
import sys
from dataclasses import dataclass
from importlib.machinery import SourceFileLoader
from types import ModuleType, SimpleNamespace

import numpy as np

from .release import ROOT, check, entries, prepare

BUDGETS = (0, 25, 50, 100, -1)
JUDGES = 30
SPLITS = 20


class _PinnedSource(SourceFileLoader):
    """Disable unverified bytecode and check the exact bytes to be compiled."""

    def __init__(self, name, path, oid):
        super().__init__(name, path)
        self.oid = oid

    def get_code(self, fullname):
        data = self.get_data(self.path)
        check(data, self.oid)
        return self.source_to_code(data, self.path)


def library(root=ROOT):
    """Load only the pinned arithmetic modules in dependency order.

    The normal package initializer imports unrelated experiments. No sys.path
    entry, source from another working tree, or cached bytecode is used.
    """
    if not __debug__:
        raise RuntimeError("The release solver requires assertions to be enabled")
    blobs = entries("train")
    module = ModuleType("_pinned_judgefolio")
    module.__path__ = []
    sys.modules[module.__name__] = module
    for key in (
        "constants",
        "portfolio",
        "methods",
        "baselines",
        "data",
        "selection",
        "metrics",
        "priors",
        "evaluate",
    ):
        name = f"code/judgefolio/{key}.py"
        sub = ModuleType(f"{module.__name__}.{key}")
        sub.__file__ = str(root / name)
        sub.__package__ = module.__name__
        sys.modules[sub.__name__] = sub
        setattr(module, key, sub)
        _PinnedSource(sub.__name__, sub.__file__, blobs[name]).exec_module(sub)
    return module


def eligible(rows, part):
    return [
        r
        for r in rows
        if r["split"] == part and r["n_labels"] == 2 and r["gold_released"]
    ]


def target(root, api, row):
    """Use the majority reference directly, including when every response is invalid."""
    name = row["task"]
    t = api.data.load_task(
        name, data_dir=root / "data", tasks=[row], labels={name: [0, 1]}, overrides={}
    )
    if (
        t.V.shape != (row["n_items_majority"], JUDGES)
        or not np.all(t.K == 2)
        or not np.isin(t.raw_votes, (-1, 0, 1)).all()
        or not np.isin(t.gold, (0, 1)).all()
        or len(set(t.item_ids)) != len(t.V)
        or not np.array_equal(t.y[t.M.any(1)], t.gold[t.M.any(1)])
    ):
        raise ValueError(f"Inconsistent release data for {name}")
    t.y = t.gold.copy()
    return t


@dataclass
class Plan:
    row: dict
    seeds: dict
    prior: dict
    history: tuple[str, ...]
    excluded: tuple[str, ...]
    nu: float


def plans(part, root=ROOT):
    prepare(part, root)
    api = library(root)
    rows = api.data.read_tasks(root / "data")
    hist = eligible(rows, "train")
    targets = eligible(rows, part)
    if (
        len(hist) != 75
        or len(targets) != (75 if part == "train" else 12)
        or len({r["source_unit"] for r in targets}) != (56 if part == "train" else 12)
    ):
        raise ValueError("Changed eligible tasks")
    if part == "test" and (
        sum(r["n_items"] for r in targets) != 10661
        or sum(r["n_clusters"] for r in targets) != 5957
        or any(r["n_items"] != r["n_items_majority"] for r in targets)
    ):
        raise ValueError("Changed external inventory")
    protocol = json.loads((root / "code/protocol.json").read_text())
    constants = api.constants.calibrated()
    nu = constants.pop("nu")
    stats = [api.priors.task_statistics(target(root, api, r)) for r in hist]
    output = []
    for r in targets:
        excluded = protocol["excluded"].get(r["task"], [])
        pool = api.priors.training_pool(stats, r["task"], r["source_unit"], excluded)
        actual = tuple(s["name"] for s in pool)
        expected = tuple(
            s["task"]
            for s in hist
            if s["source_unit"] != r["source_unit"]
            and s["task"] != r["task"]
            and s["task"] not in excluded
        )
        if not actual or actual != expected:
            raise ValueError("History leakage")
        prior = api.priors.make_prior(r["family"], pool, **constants)
        if not np.isfinite(prior["g"]).all():
            raise ValueError("Non-finite history")
        output.append(
            Plan(r, protocol["seeds"][r["task"]], prior, actual, tuple(excluded), nu)
        )
    return output


def splits(task, plan, api):
    """Pass no reference data to the authors' entropy/split routine."""
    parts = api.selection.make_splits(task.cluster, task.entropy, plan.seeds["split"])
    if parts is None or len(parts) != SPLITS:
        raise ValueError(f"{task.name} fails author split minimum")
    rng = np.random.default_rng(plan.seeds["tie"])
    for i, r in enumerate(parts):
        keys = {k: rng.random(JUDGES) for k in api.constants.BUDGETS}
        if (
            len(set(task.cluster[r["seq"]]) & set(task.cluster[r["ev"]]))
            or not np.array_equal(
                np.sort(np.r_[r["seq"], r["ev"]]), np.arange(len(task.V))
            )
            or not np.array_equal(np.sort(r["seq"]), np.sort(r["rseq"]))
            or np.any(np.diff(task.entropy[r["seq"]]) > 0)
        ):
            raise ValueError("Bad split")
        yield SimpleNamespace(
            index=i, ev=r["ev"], audit=r["seq"], random=r["rseq"], keys=keys
        )


def describe(plan, task, parts):
    sizes = np.unique(task.cluster, return_counts=True)[1]
    return {
        "task": task.name,
        "source": task.source_unit,
        "family": task.family,
        "n": len(task.V),
        "clusters": len(sizes),
        "largest_cluster": int(sizes.max()),
        "effective_clusters": len(task.V) ** 2 / float(sizes @ sizes),
        "invalid": int((~task.M).sum()),
        "incomplete": int((~task.M.all(1)).sum()),
        "empty": int((~task.M.any(1)).sum()),
        "minority": int(min(task.y.sum(), len(task.y) - task.y.sum())),
        "smallest_audit": min(len(s.audit) for s in parts),
        "smallest_eval": min(len(s.ev) for s in parts),
        "split_seed": plan.seeds["split"],
        "tie_seed": plan.seeds["tie"],
        "n_history": len(plan.history),
        "n_family": plan.prior["n_family"],
        "history": " ".join(plan.history),
        "exclusions": " ".join(plan.excluded),
    }
