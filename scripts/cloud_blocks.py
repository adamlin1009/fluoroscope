"""Bounded scheduling for independent blocks of ordered, blocking fits."""

import math
import re
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from threading import Lock


def _blocks[T](jobs: list[tuple[str, T, int]]) -> list[list[tuple[str, T, int]]]:
    blocks = []
    names = set()
    for job in jobs:
        name, _, _ = job
        if len(jobs) == 1 and name == "pilot":
            return [[job]]
        if not isinstance(name, str) or not re.fullmatch(
            r"[0-9]+/[A-Za-z0-9][A-Za-z0-9_.-]*", name
        ):
            raise ValueError(f"Invalid fit name: {name!r}")
        if name in names:
            raise ValueError(f"Duplicate fit name: {name}")
        names.add(name)
        block = name.split("/")[0]
        if block == str(len(blocks)):
            blocks.append([])
        elif block != str(len(blocks) - 1):
            raise ValueError("Expected contiguous blocks in order starting at 0")
        blocks[-1].append(job)
    return blocks


def run_blocks[T, R](
    jobs: list[tuple[str, T, int]],
    width: int,
    fit: Callable[[tuple[str, T, int]], R],
    deadline: float,
) -> dict[str, R]:
    """Run one fit per active block, allowing 1200 seconds before the UNIX deadline.

    Admission under the lock marks a fit as in flight. The first failure closes
    admission for every worker. Already admitted fits finish before it is raised.
    """
    if type(width) is not int or not 1 <= width <= 6:
        raise ValueError("width must be an integer from 1 through 6")
    if not math.isfinite(deadline):
        raise ValueError("deadline must be finite")
    blocks = _blocks(jobs)
    remaining = iter(blocks)
    gate = Lock()
    failure = None

    def worker():
        nonlocal failure
        records = {}
        while True:
            with gate:
                if failure is not None or (block := next(remaining, None)) is None:
                    return records
            for job in block:
                with gate:
                    if failure is not None:
                        return records
                    if time.time() + 1200 > deadline:
                        failure = TimeoutError(f"Insufficient time for {job[0]}")
                        return records
                try:
                    records[job[0]] = fit(job)
                except BaseException as exc:  # noqa: BLE001
                    # Defer even interrupts until the other active fits have drained.
                    with gate:
                        if failure is None:
                            failure = exc
                    return records

    records = {}
    with ThreadPoolExecutor(max_workers=width) as pool:
        try:
            workers = [pool.submit(worker) for _ in range(min(width, len(blocks)))]
            for future in workers:
                records.update(future.result())
        except BaseException as exc:
            # Stop further work if the caller is interrupted during submit or join.
            with gate:
                failure = exc
            raise
    if failure is not None:
        raise failure
    return {name: records[name] for name, _, _ in jobs}
