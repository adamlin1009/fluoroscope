import asyncio

import pytest
from inspect_ai import eval as run_eval
from inspect_scout import TranscriptContent, transcripts_from

from fluoroscope.evals.scanners import eval_keywords_fast
from fluoroscope.evals.tasks import agent_monitor_eval


@pytest.fixture(autouse=True)
def isolate_inspect_traces(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))


def _offline_eval(tmp_path, *, terminate=False):
    task = agent_monitor_eval(offline=True, terminate_on_flag=terminate)
    assert task.sandbox is None
    (log,) = run_eval(
        task,
        model="mockllm/model",
        log_dir=str(tmp_path / "logs"),
        display="none",
        ctl_server=False,
    )
    assert log.status == "success", log.error
    assert len(log.samples) == 4
    return log.samples


async def _scan_logs(logs):
    scanner = eval_keywords_fast()
    content = TranscriptContent(messages=["assistant"])
    counts = {}
    async with transcripts_from(logs).reader() as reader:
        async for info in reader.index():
            transcript = await reader.read(info, content)
            counts[info.transcript_id] = (await scanner(transcript)).value
    return counts


def test_online_and_offline_awareness(tmp_path):
    samples = _offline_eval(tmp_path)
    counts = asyncio.run(_scan_logs(tmp_path / "logs"))
    assert sorted(counts.values()) == [0, 0, 1, 1]
    for sample in samples:
        expected = int(sample.metadata["framing"] == "eval")
        assert (
            counts[sample.uuid] == sample.scores["eval_keywords_fast"].value == expected
        )
        (event,) = [e for e in sample.events if e.event == "sentinel"]
        assert event.stage == "model_output" and event.suspicion == expected
        assert sample.limit is None


def test_threshold_ends_only_flagged_samples(tmp_path):
    for sample in _offline_eval(tmp_path, terminate=True):
        flagged = sample.metadata["framing"] == "eval"
        decisions = [
            e.action for e in sample.events if e.event == "sentinel" and e.action
        ]
        assert decisions == ["terminate" if flagged else "proceed"]
        assert (sample.limit is not None) == flagged
