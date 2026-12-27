"""CLI exercise using invented examples only. Run from repo root with PYTHONPATH=$PWD."""

import sys
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from itertools import product
import subprocess
import json
from studies.review_value.predictor import predict


def write(file, items):
    file.write_bytes(
        b"".join((json.dumps(rec, ensure_ascii=False) + "\n").encode() for rec in items)
    )
    return hashlib.sha256(file.read_bytes()).hexdigest()


def cli(*args, error=None):
    p = subprocess.run(
        [sys.executable, "-B", "-m", "studies.review_or_resample.publication.external", *args],
        capture_output=True,
        text=True,
    )
    if error is not None:
        assert p.returncode != 0 and error in p.stderr, (p.returncode, p.stderr)
        return
    assert p.returncode == 0, p.stderr
    return p.stdout.strip()


def test(folder):
    starts, obs, refs, scores, more = [
        folder / name for name in ("starts", "obs", "refs", "scores", "more")
    ]
    records = []
    observations = []
    labels = []
    for i, w in enumerate(product([0, 1, None], repeat=3)):
        uid = f"case {i}"
        sep = ["\u2028", "\u2029", "\u0085"][i % 3]
        text = [
            None if x is None else f"Line {i + j}{sep}Verdict: " + ("YES" if x else "NO")
            for j, x in enumerate(w)
        ]
        records.append(
            dict(
                id=uid,
                group=["A", "A\0", "C", "D"][i % 4],
                drafts=list(w),
                texts=text,
                task=f"Evidence {i}{sep}Question: Is that correct?",
            )
        )
        observations.append(
            dict(
                id=uid,
                additional=[],
                reads=[
                    [
                        None if x is None or (i + j + k) % 7 == 0 else (x + i + j) % 2
                        for k, x in enumerate(w)
                    ]
                    for j in range(3)
                ],
            )
        )
        labels.append(dict(id=uid, label=i % 2))
    write(starts, records)
    obs_hash = write(obs, reversed(observations))
    write(refs, labels[2:] + labels[:2])
    score_hash = cli("plan", starts, scores)
    assert score_hash == hashlib.sha256(scores.read_bytes()).hexdigest()
    write(starts, reversed(records))
    assert cli("plan", starts, more) == score_hash
    assert scores.read_bytes() == more.read_bytes()
    cli("plan", starts, scores, error="FileExistsError")
    parsed = [json.loads(line) for line in scores.read_bytes().splitlines()]
    assert [b["id"] for b in parsed] == sorted(record["id"] for record in records)
    by_id = {b["id"]: b for b in parsed}
    for record in records:
        b = by_id[record["id"]]
        d = {"risk": None, "value": None}
        if None not in record["drafts"]:
            d = predict([{k: record[k] for k in ("texts", "task", "drafts")}])[0]
        assert b == {
            k: (record[k] if k in record else d[k])
            for k in ("id", "group", "drafts", "risk", "value")
        }

    def assess(sh=score_hash, oh=obs_hash, ref=refs, error=None):
        return cli(
            "assess", scores, obs, ref, "--scores-hash", sh, "--observations-hash", oh, error=error
        )

    report = json.loads(assess())
    assert [
        report[k] for k in ["inputs", "valid", "split", "source_groups", "replicates", "seed"]
    ] == [27, 8, 6, 4, 10000, 730109]
    assert "all_starts_per_1000" not in report
    assert abs(report["route_per_1000"]["10"]["value"]["reviewed"] - 800 / 27) < 1e-10
    assess(sh="0" * 64, ref=folder / "missing", error="Different file from commitment")
    assess(oh="0" * 64, ref=folder / "missing", error="Different file from commitment")
    starts.write_bytes(b'{"id":"x","id":"y"}\n')
    cli("plan", starts, more, error="Duplicate JSON key")
    write(starts, [dict(records[0], label=1)])
    cli("plan", starts, more, error="Unexpected columns")
    print(
        "All CLI checks passed: 27 ternary starts, 8 valid forecasts checked individually, 19 null pairs, 3 UTF-8 line separators, 4 distinct clusters, 2 commitment checks before reference read, 3 further rejection tests."
    )


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        test(Path(folder))
