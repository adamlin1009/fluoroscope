"""Bound concurrent retrieval of separate, already completed job directories."""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from pathlib import PurePosixPath


def fetch_all(jobs, fetch, width=4):
    """Preflight the full list, then drain outstanding calls before propagating errors."""
    if type(width) is not int or width < 1:
        raise ValueError("Transfer width must be a positive integer")
    jobs = tuple(jobs)
    paths = set()
    for job in jobs:
        name = job[0]
        if (
            not isinstance(name, str)
            or "\0" in name
            or any(part in ("", ".", "..") for part in name.split("/"))
        ):
            raise ValueError(f"Invalid relative job directory {name!r}")
        path = PurePosixPath(name)
        if path in paths:
            raise ValueError(f"Duplicate job directory {name!r}")
        paths.add(path)
    if any(paths.intersection(path.parents) for path in paths):
        raise ValueError("Overlapping job directories")

    remaining = iter(jobs)
    with ThreadPoolExecutor(max_workers=width) as pool:
        active = {pool.submit(fetch, job) for job in islice(remaining, width)}
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            for future in done:
                future.result()
            active.update(
                pool.submit(fetch, job) for job in islice(remaining, len(done))
            )
