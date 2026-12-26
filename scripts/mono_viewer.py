"""Freeze worked examples from the first twelve paired pilot draws, without texts."""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from committee_source import read
from mono_cost import POLICIES, choose
from mono_evaluate import packet
from mono_fit import DRAWS, SEED, load
from mono_query import BIT, ROOT, TERMINAL, counts, policy, space, truth
from mono_rules import GROUPS, MONOTONE, design, positive_weights, samples
from mono_rules import counts as margins
from mono_source import DOC

EXAMPLES = 12
METHODS = ("monotone", "cheap", "single", "majority")


def tree(plan, rule, state=ROOT):
    """Encode as [seat, subtree if B, subtree if A] or a final vote 0/1."""
    k = int(plan[state])
    if k == TERMINAL:
        output = int(space()[3][state, rule])
        if output not in (0, 1):
            raise ValueError("Unresolved leaf")
        return output
    return [k, *(tree(plan, rule, i) for i in space()[1][state, k])]


def validate(t, decisions, costs):
    for word in range(32):
        node = t
        known = set()
        while isinstance(node, list):
            k = node[0]
            if k in known:
                raise ValueError("Repeated judge")
            known.add(k)
            node = node[1 + ((word >> k) & 1)]
        if node != decisions[word] or len(known) != costs[word]:
            raise ValueError("Serialized tree changed result")


def payload(root, raw):
    summary = {
        (int(r["team"]), r["policy"]): [
            round(float(r["agreement_pct"]), 5),
            round(float(r["eval_adaptive"]), 5),
        ]
        for r in read(root / "cost/teams.csv")
    }
    labels = {
        r["rank"]: r["model"]
        for r in read(DOC / "votes/roster.csv")
        if r["status"] == "included"
    }
    frozen = packet(raw, only=25)[25]
    _, rank, v, y = load(DOC / "votes", "pilot")
    pilots = v[:, :, 1] - v[:, :, 0]
    teams = list(combinations(range(len(rank)), 5))
    best, costs, actions = policy(counts(((pilots[:, np.asarray(teams)] > 0) @ BIT).T))
    votes = truth(MONOTONE)
    rows = []
    for j, team in enumerate(teams):
        pat, sign = design(pilots[:, team], 2 * y - 1)
        # Use the exact original shape of the permutation matrix before subsetting.
        ids = samples(len(pat), 100, DRAWS, np.random.default_rng([SEED, j]))[
            :EXAMPLES, :25
        ]
        d = margins(pat, sign, ids).astype(int)
        n = margins(pat, np.ones_like(sign), ids).astype(int)
        w = (n + d) // 2
        all_fit, tied = choose(d, best[j], frozen[j, :, :EXAMPLES])
        use = all_fit[[POLICIES.index(k) for k in METHODS]].T
        trees = {}
        for rule in np.unique(use):
            encoded = tree(actions[j, rule], rule)
            validate(encoded, votes[rule], costs[j, rule])
            trees[str(MONOTONE[rule])] = encoded
        rows.append(
            {
                "r": [rank[i] for i in team],
                "splits": len(pat),
                "stats": [summary[j, k] for k in METHODS],
                "trees": trees,
                "draws": [
                    [
                        n[i].tolist(),
                        w[i].tolist(),
                        MONOTONE[use[i]].tolist(),
                        int(tied[i]),
                    ]
                    for i in range(EXAMPLES)
                ],
            }
        )
    return {
        "names": labels,
        "patterns": GROUPS,
        "weights": {str(m): positive_weights(m).tolist() for m in MONOTONE},
        "teams": rows,
        "draws": DRAWS,
    }


def build(root, raw, out):
    code = Path(__file__).with_name("mono_explorer.html").read_text()
    data = payload(root, raw)
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False)
    if code.count("@@ARCHIVE@@") != 1:
        raise ValueError("Invalid placeholder")
    html = code.replace("@@ARCHIVE@@", encoded.replace("<", "\\u003c"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for label in ("root", "masks", "out"):
        cli.add_argument(label, type=Path)
    args = cli.parse_args()
    build(args.root, args.masks, args.out)
