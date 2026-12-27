"""Private CPU replay of the prespecified development fits. Never opens prospective records."""

import argparse
import json
import platform
import re
import time
from pathlib import Path

import numpy as np
import scipy
import sklearn
from threadpoolctl import threadpool_limits

from .archive import DEVELOPMENT, encode, read_archive, require, sha, targets
from .features import extract, matrix
from .fit import final_models, folds, partition, tune
from .runtime import AXES, load, score


def write(path, obj):
    with path.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(obj, sort_keys=True, allow_nan=False, indent=2))
        stream.write("\n")


def submit(name, cases, features, y, train, test, folder):
    train_sources = {cases[i]["component"] for i in train}
    test_sources = {cases[i]["component"] for i in test}
    require(train_sources.isdisjoint(test_sources), "Linked cases cross the validation boundary")
    started = time.perf_counter()
    tag = "outer" if name == "final" else name
    choices, means, holdouts = tune(cases, features, y, train, 5 if name == "final" else 4, tag)
    part = partition(features, y, train, test)
    params, guesses = final_models(part, choices)
    if name == "final":
        np.savez_compressed(folder / "projection.npz", idf=part.basis.idf, axes=part.basis.axes)
        params["projection_sha256"] = sha((folder / "projection.npz").read_bytes())
        write(folder / "coefficients.json", params)
        model, basis = load(folder)
        verify = score(*matrix(features, basis), model)
        expected = score(part.x, part.names, params)
        for key in AXES:
            np.testing.assert_array_equal(expected[key], verify[key])
    write(folder / f"{name}.private.json", dict(inner=holdouts, test=test.tolist()))
    log = dict(n_train=len(train), n_test=len(test), selected=choices, validation=means)
    print(name, "completed in", round(time.perf_counter() - started, 2), "s", flush=True)
    return guesses, log


def validate(cases, features, y, splits, name, folder):
    scores = {k: np.full(len(y), np.nan) for k in AXES}
    assignment = np.full(len(y), -1)
    logs = {}
    for number, (key, test) in enumerate(splits.items()):
        require((assignment[test] == -1).all(), "Repeated assessment case")
        train = np.setdiff1d(np.arange(len(y)), test)
        prediction, logs[key] = submit(key, cases, features, y, train, test, folder)
        assignment[test] = number
        for k, column in prediction.items():
            scores[k][test] = column
    require(all(np.isfinite(v).all() for v in scores.values()), "Missing predictions")
    np.savez_compressed(folder / f"{name}.private.npz", fold=assignment, **scores)
    return logs


def benchmark(inputs, folder):
    model, basis = load(folder)

    def clock():
        return np.array([time.process_time(), time.perf_counter()])

    t0 = clock()
    features, names = matrix(extract(inputs), basis)
    t1 = clock()
    y = score(features, names, model)
    t2 = clock()
    # Every output must be insensitive to batch composition and joint slot permutation.
    take = np.arange(len(inputs))[::23]
    altered = [
        dict(
            task=inputs[i]["task"],
            texts=inputs[i]["texts"][::-1],
            drafts=inputs[i]["drafts"][::-1],
        )
        for i in take[::-1]
    ]
    other = score(*matrix(extract(altered), basis), model)
    for key in AXES:
        np.testing.assert_array_equal(y[key][take], other[key][::-1])
    return dict(
        n=len(inputs),
        batch_reversal_checks=len(take),
        extraction=dict(zip(("cpu_s", "wall_s"), (t1 - t0).tolist(), strict=True)),
        scoring=dict(zip(("cpu_s", "wall_s"), (t2 - t1).tolist(), strict=True)),
    )


def run(name):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Supply a fresh run name")
    folder = DEVELOPMENT / name
    folder.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    cases, counts = read_archive()
    write(folder / "counts.json", counts)
    with (folder / "development.private.jsonl").open("x", encoding="utf-8") as stream:
        for case in cases:
            stream.write(encode(case) + "\n")
    inputs = [row["inputs"] for row in cases]
    features = extract(inputs)
    y = np.array([targets(row) for row in cases])
    indices = np.arange(len(y))
    print("Verified", len(y), "valid triples", flush=True)
    outer = {f"outer_{i}": m for i, m in enumerate(folds(cases, indices, 5, "outer"))}
    transfer = {
        f"holdout_{corpus}": np.array([i for i, r in enumerate(cases) if r["corpus"] == corpus])
        for corpus in ("tabfact", "boolq")
    }
    tuning = validate(cases, features, y, outer, "nested", folder)
    tuning.update(validate(cases, features, y, transfer, "transfer", folder))
    _, tuning["final"] = submit("final", cases, features, y, indices, indices[:0], folder)
    write(folder / "tuning.json", tuning)
    runtime = benchmark(inputs, folder)
    runtime["elapsed_s"] = time.perf_counter() - start
    runtime["software"] = dict(
        python=platform.python_version(),
        sklearn=sklearn.__version__,
        scipy=scipy.__version__,
        numpy=np.__version__,
    )
    runtime["fit_code"] = {
        p.name: sha(p.read_bytes())
        for p in sorted(Path(__file__).parent.glob("*.py"))
        if p.stem in {"archive", "features", "fit", "runtime", "train"}
    }
    write(folder / "timing.json", runtime)
    print("Complete", round(runtime["elapsed_s"], 2), "s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", help="new local subdirectory of the private development archive")
    with threadpool_limits(limits=1):
        run(parser.parse_args().name)


if __name__ == "__main__":
    main()
