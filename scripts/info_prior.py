"""Learn the rank-aware and rank-free local mappings from old public packets."""

import argparse
from pathlib import Path

import numpy as np
from committee_source import read, write
from hh_evaluate import fingerprint
from hh_policy import labels, panel
from info_math import DOC, OBS, design, law, outcomes, pooled, teams, totals
from mono_rules import GROUPS

ROOT = DOC.parent
SOURCES = {
    "summarize": ROOT / "dissent" / "votes",
    "helpful": ROOT / "audit-transfer/votes/anthropic_helpful",
    "harmless": ROOT / "audit-transfer/votes/anthropic_harmless",
}
CUTOFF = 1e-14


def history():
    for directory in ("audit-transfer", "dissent"):
        packet = ROOT / directory
        if fingerprint(packet / "votes") != read(packet / "packet.csv")[0]["sha256"]:
            raise ValueError("Historical packet changed")
    previous = {}
    names = None
    for tag, folder in SOURCES.items():
        frames = []
        for split in ("pilot", "evaluation"):
            roster, idx, v = panel(folder, split)
            if names is None:
                names = roster
            if roster != names or len(roster) != 13:
                raise ValueError("Prior panel mismatch")
            y = labels(folder, idx, split)
            frames.append((v, y))
        previous[tag] = frames
    return names, previous


def learn(out):
    names, data = history()
    ranking = [r["model"] for r in read(ROOT / "reward/selection/rank.csv")]
    stats = np.stack([(v == y[:, None]).mean(axis=0) for (v, y), _ in data.values()])
    scores = stats.mean(axis=0)
    order = sorted(
        range(len(names)), key=lambda j: (-scores[j], ranking.index(names[j]))
    )
    panels = teams(names, [names[i] for i in order])
    if panels.shape != (89, 5):
        raise ValueError("Incorrect team count")
    records = []
    for j, k in enumerate(order):
        records.append(
            {
                "position": j + 1,
                "model": names[k],
                "non_safety_rank": ranking.index(names[k]) + 1,
                "historical_agreement_pct": scores[k] * 100,
                **{tag: 100 * stats[i, k] for i, tag in enumerate(data)},
            }
        )
    maps = []
    for (v, y), (test, reference) in data.values():
        size, wins = totals(*design(v, y, panels))
        prob = law(size, wins, len(y))
        gain = outcomes(test, reference, panels)[2].mean(axis=0)
        maps.append(pooled(gain, prob))
    rows = []
    for num, kind in enumerate(("rank", "size")):
        all_tasks = np.stack([r[num] for r in maps])
        combined = all_tasks.mean(axis=0)
        for j, array in enumerate(combined):
            for i, ((n, w), value) in enumerate(zip(OBS, array, strict=True)):
                rows.append(
                    {
                        "key": kind,
                        "position": j,
                        "labels": n,
                        "wins": w,
                        "members": " ".join(str(k + 1) for k in GROUPS[j])
                        if num == 0
                        else "",
                        "signed_contribution_pp": value,
                        "accept": int(value > CUTOFF),
                        **{task: all_tasks[z, j, i] for z, task in enumerate(data)},
                    }
                )
    out.mkdir(parents=True)
    write(out / "order.csv", records)
    write(out / "actions.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    learn(parser.parse_args().out)
