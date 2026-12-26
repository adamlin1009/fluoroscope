"""Run one registered stage on explicit public inputs. No network access."""

import argparse
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path

from threadpoolctl import threadpool_limits

from .compute import point
from .release import REVISION, ROOT
from .resample import fixed, refit
from .settings import WORKERS
from .study import library, plans


def init(root):
    global api
    api = library(root)
    threadpool_limits(1)


def worker(args):
    stage, plan, root, out = args
    begin = time.perf_counter()
    f = {"point": point, "fixed": fixed, "refit": refit}[stage]
    result = f(plan, root, out, api)
    return plan.row["task"], result, time.perf_counter() - begin


def run(part, stage, out, root=ROOT, workers=WORKERS):
    start = time.perf_counter()
    jobs = plans(part, root)
    out.mkdir(parents=True, exist_ok=True)
    marker = out / f"{stage}.json"
    if marker.exists():
        raise FileExistsError(marker)
    meta = {
        "part": part,
        "stage": stage,
        "release": REVISION,
        "started": datetime.now(UTC).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "workers": workers,
        "thread_limit": 1,
        "versions": {
            m: version(m)
            for m in ("numpy", "scipy", "pandas", "matplotlib", "threadpoolctl")
        },
        "commit": os.environ.get("FLUOROSCOPE_COMMIT", "unrecorded"),
        "tasks": {},
    }
    with ProcessPoolExecutor(
        max_workers=workers, initializer=init, initargs=(root,)
    ) as executor:
        it = executor.map(worker, [(stage, p, root, out) for p in jobs])
        for i, (name, n, elapsed) in enumerate(it, 1):
            meta["tasks"][name] = {"rows": int(n), "seconds": elapsed}
            print(f"{stage} {i:02d}/{len(jobs)} {name} {n} {elapsed:.2f}s", flush=True)
    meta["seconds"] = time.perf_counter() - start
    meta["finished"] = datetime.now(UTC).isoformat()
    marker.write_text(json.dumps(meta, indent=2) + "\n")
    print(stage, "complete", meta["seconds"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=("train", "test"))
    parser.add_argument("stage", choices=("point", "fixed", "refit"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--workers", type=int, default=WORKERS)
    run(**vars(parser.parse_args()))
