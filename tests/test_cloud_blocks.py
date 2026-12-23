"""Exercise scheduling with synthetic jobs, a fake clock, and synchronization points."""

from pathlib import Path
from threading import Barrier, Event, Lock
from types import SimpleNamespace

import pytest


@pytest.fixture
def scheduler(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import cloud_blocks

    monkeypatch.setattr(cloud_blocks, "time", SimpleNamespace(time=lambda: 100))
    return cloud_blocks


def _jobs(names):
    return [(name, object(), seed) for seed, name in enumerate(names)]


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 6])
def test_parallel_blocks_keep_fit_and_result_order(scheduler, width):
    jobs = _jobs([f"{i}/{key}" for i in range(6) for key in ("z", "a", "m")])
    gate = Lock()
    first_wave = Barrier(width, timeout=5)
    second_block_complete = Event()
    active = set()
    completed = []

    def fit(job):
        name, train, _ = job
        block, key = name.split("/")
        with gate:
            assert block not in active
            active.add(block)
            assert len(active) <= width
        if int(block) < width and key == "z":
            first_wave.wait()
        if width > 1 and name == "0/z":
            assert second_block_complete.wait(timeout=5)
        with gate:
            active.remove(block)
            completed.append(name)
        if name == "1/m":
            second_block_complete.set()
        return train

    result = scheduler.run_blocks(jobs, width, fit, deadline=1400)
    assert list(result.items()) == [(name, train) for name, train, _ in jobs]
    for i in range(6):
        assert [name for name in completed if name.startswith(f"{i}/")] == [
            f"{i}/z",
            f"{i}/a",
            f"{i}/m",
        ]
    if width == 1:
        assert completed == list(result)
    else:
        assert completed.index("1/m") < completed.index("0/z")


@pytest.mark.parametrize("width", [True, 0, -1, 7, 1.5, "2"])
def test_width_checked_before_dispatch(scheduler, width):
    with pytest.raises(ValueError, match="width"):
        scheduler.run_blocks(_jobs(["pilot"]), width, pytest.fail, deadline=1400)


@pytest.mark.parametrize(
    "names",
    [
        ["1/a"],
        ["0/a", "2/b"],
        ["0/a", "1/b", "0/c"],
        ["0/a", "0/a"],
        ["00/a"],
        ["0/a", "pilot"],
        ["0/.."],
        ["0/a/b"],
        ["0/"],
    ],
)
def test_all_jobs_validated_before_launch(scheduler, names):
    with pytest.raises(ValueError):
        scheduler.run_blocks(_jobs(names), 2, pytest.fail, deadline=1400)


@pytest.mark.parametrize("deadline", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_deadline_rejected(scheduler, deadline):
    with pytest.raises(ValueError, match="deadline"):
        scheduler.run_blocks(_jobs(["pilot"]), 1, pytest.fail, deadline)


def test_pilot_boundary(scheduler):
    jobs = _jobs(["pilot"])
    with pytest.raises(TimeoutError, match="pilot"):
        scheduler.run_blocks(jobs, 1, pytest.fail, deadline=1299)
    assert scheduler.run_blocks(jobs, 6, lambda job: job, deadline=1300) == {
        "pilot": jobs[0]
    }


@pytest.mark.parametrize("next_fit", ["0/b", "1/a"])
def test_deadline_rechecked_before_every_fit(scheduler, next_fit):
    jobs = _jobs(["0/a", next_fit])
    started = []

    def fit(job):
        started.append(job)
        scheduler.time.time = lambda: 201

    with pytest.raises(TimeoutError, match=next_fit):
        scheduler.run_blocks(jobs, 1, fit, deadline=1400)
    assert started == jobs[:1]


@pytest.mark.parametrize("late_failure", [False, True])
def test_error_drains_active_fit_and_stops_dispatch(
    scheduler, monkeypatch, late_failure
):
    # The other fit can finish only once the failing worker has exited.
    worker_exited = Event()

    class ObservedPool(scheduler.ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            future = super().submit(*args, **kwargs)
            future.add_done_callback(lambda _: worker_exited.set())
            return future

    monkeypatch.setattr(scheduler, "ThreadPoolExecutor", ObservedPool)
    jobs = _jobs(["0/a", "0/b", "1/a", "1/b", "2/a"])
    active = Barrier(2, timeout=5)
    drained = Event()
    started = []
    error = RuntimeError("first failure")

    def fit(job):
        started.append(job[0])
        active.wait()
        if job[0] == "0/a":
            raise error
        assert worker_exited.wait(timeout=5)
        drained.set()
        if late_failure:
            raise RuntimeError("later failure")

    with pytest.raises(RuntimeError) as exc:
        scheduler.run_blocks(jobs, 2, fit, deadline=1400)
    assert exc.value is error
    assert drained.is_set()
    assert sorted(started) == ["0/a", "1/a"]


def test_interrupted_dispatch_stops_running_worker(scheduler, monkeypatch):
    first_fit = Event()
    closing = Event()
    started = []

    class InterruptedPool(scheduler.ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            super().submit(*args, **kwargs)
            assert first_fit.wait(timeout=5)
            raise KeyboardInterrupt

        def __exit__(self, *args):
            closing.set()
            return super().__exit__(*args)

    def fit(job):
        started.append(job[0])
        first_fit.set()
        assert closing.wait(timeout=5)

    monkeypatch.setattr(scheduler, "ThreadPoolExecutor", InterruptedPool)
    with pytest.raises(KeyboardInterrupt):
        scheduler.run_blocks(_jobs(["0/a", "0/b", "1/a"]), 2, fit, deadline=1400)
    assert started == ["0/a"]
