"""Exercise transfer scheduling entirely in memory."""

from pathlib import Path
from threading import Barrier, Event, Lock

import pytest


@pytest.fixture
def fetch_all(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from cloud_transfer import fetch_all

    return fetch_all


def _jobs(*names):
    return [(name, "train.jsonl", 7100 + i) for i, name in enumerate(names)]


@pytest.mark.parametrize("width", [2, 4])
def test_bounded_parallel_siblings(fetch_all, width):
    jobs = _jobs(
        *(f"{i}/{cue}-balanced" for i in range(4) for cue in ("wish", "mention"))
    )
    barrier = Barrier(width, timeout=5)
    lock = Lock()
    seen = []
    active = peak = 0

    def fetch(job):
        nonlocal active, peak
        with lock:
            seen.append(job)
            active += 1
            peak = max(peak, active)
        barrier.wait()
        with lock:
            active -= 1

    fetch_all(jobs, fetch, **({} if width == 4 else {"width": width}))
    assert peak == width
    assert sorted(seen) == sorted(jobs)


def test_empty_and_pilot(fetch_all):
    seen = []
    fetch_all([], seen.append)
    jobs = _jobs("pilot")
    fetch_all(jobs, seen.append)
    assert seen == jobs


@pytest.mark.parametrize("width", [False, 0, -2, 1.5])
def test_invalid_width(fetch_all, width):
    with pytest.raises(ValueError, match="width"):
        fetch_all(_jobs("pilot"), pytest.fail, width)


@pytest.mark.parametrize(
    "names",
    [
        ("0/wish", "0/wish"),
        ("0", "0/wish"),
        ("0/wish/part", "0"),
        ("",),
        (".",),
        ("../x",),
        ("0/../x",),
        ("/x",),
        ("x//a",),
        ("x/./a",),
        ("x/",),
        ("x\0",),
    ],
)
def test_preflight_before_any_fetch(fetch_all, names):
    seen = []
    with pytest.raises(ValueError):
        fetch_all(_jobs("pilot", *names), seen.append)
    assert not seen


def test_error_stops_submission_and_drains_started_calls(fetch_all):
    failure = OSError("verification failed")
    started = Event()
    failing = Event()
    finished = Event()
    seen = []

    def fetch(job):
        seen.append(job[0])
        if job[0] == "first":
            assert started.wait(5)
            failing.set()
            raise failure
        started.set()
        assert failing.wait(5)
        # Keep the other transfer in progress when the failure is observed.
        finished.wait(0.05)
        finished.set()

    with pytest.raises(OSError) as raised:
        fetch_all(_jobs("first", "second", "third"), fetch, width=2)
    assert raised.value is failure
    assert finished.is_set()
    assert sorted(seen) == ["first", "second"]
