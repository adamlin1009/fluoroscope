"""Score valid triples from numerical parameters without importing training or reading data."""

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from .features import RANK, WIDTH, Basis, extract, matrix

HERE = Path(__file__).resolve().parent
ABLATIONS = ("full", "votes", "no_vote", "no_semantic", "no_source", "question")
DIRECT = ("risk", "value")
RAW = ("risk_same_penalty", "panel_failure_raw", "value_raw")
EVENTS = ("correction", "harm", "lost", "wrong", "defer")
OTHER = ("component_value", "rescue_only", "srr", "srr_adjusted", "lexical", "semantic")
EXTRA = tuple(f"{target}_{view}" for view in (*ABLATIONS[1:], "boost") for target in DIRECT)
AXES = (*DIRECT, *RAW, *EVENTS, *OTHER, *EXTRA)


def standardize(x, model):
    return np.clip((x - np.asarray(model["center"])) * np.asarray(model["inverse"]), -5, 5)


def linear(x, coefficients):
    a = np.asarray(coefficients)
    return a[0] + np.einsum("ij,j...->i...", x, a[1:], optimize=False)


def trees(x, model):
    """Match sklearn regression trees' float32 split input and float64 thresholds."""
    x = np.asarray(x, dtype=np.float32)

    def traverse(tree, selected):
        if isinstance(tree, (int, float)):
            result[selected] += tree
            return
        col, threshold, left, right = tree
        le = x[selected, col].astype(float) <= threshold
        traverse(left, selected[le])
        traverse(right, selected[~le])

    result = np.full(len(x), model["initial"], dtype=float)
    for tree in model["trees"]:
        traverse(tree, np.arange(len(x)))
    return result


def transition(prob):
    """Ordered cells C→C, C→W, C→D, W→C, W→W, W→D."""
    _, spoiled, lost, rescued, remained_wrong, avoided_wrong = prob.T
    return dict(
        correction=rescued,
        harm=spoiled,
        lost=lost,
        wrong=spoiled + remained_wrong,
        defer=lost + avoided_wrong,
        component_value=rescued - spoiled - lost,
    )


def head(x, params):
    if "constant" in params:
        y = np.full(len(x), params["constant"])
        return y, y
    logits = linear(x, params["coefficients"])
    return expit(logits), expit(logits - np.log(params["weight"]))


def score(x, names, model):
    if list(names) != model["features"]:
        raise ValueError("Feature order inconsistent with fit")
    z = standardize(x, model)
    out = {
        "lexical": x[:, names.index("r.lexical_mean")],
        "semantic": x[:, names.index("sr.semantic_mean")],
    }
    for key, coefficients in model["ridge"].items():
        values = linear(z, coefficients)
        out[key] = values if key in RAW else values.clip(0 if key.startswith("risk") else -1, 1)
    for key, spec in model["boost"].items():
        out[key] = trees(z, spec).clip(0 if key == "risk_boost" else -1, 1)
    discrepancy = out["risk_same_penalty"] - out["panel_failure_raw"] - out["value_raw"]
    if np.max(np.abs(discrepancy), initial=0) > 1e-10:
        raise ValueError("Ridge identity violated")
    out.update(transition(softmax(linear(z, model["joint"]), axis=1)))
    plus, p = head(z, model["rescue"])
    minus, m = head(z, model["loss"])
    out.update(rescue_only=plus, srr=plus - minus, srr_adjusted=p - m)
    if set(out) != set(AXES) or not all(np.isfinite(v).all() for v in out.values()):
        raise ValueError("Invalid predictor output")
    # Canonical rounding avoids hardware-dependent tie breaks at the last few bits.
    return {k: np.round(out[k], 12) for k in AXES}


def load(folder):
    params = json.loads((folder / "coefficients.json").read_text(encoding="utf-8"))
    path = folder / "projection.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != params["projection_sha256"]:
        raise ValueError("Projection checksum changed")
    with np.load(path, allow_pickle=False) as stored:
        if set(stored.files) != {"idf", "axes"}:
            raise ValueError("Unexpected text parameters")
        basis = Basis(stored["idf"], stored["axes"])
    if basis.idf.shape != (WIDTH,) or basis.axes.shape != (RANK, WIDTH):
        raise ValueError("Unexpected text dimensions")
    return params, basis


@lru_cache(maxsize=1)
def frozen():
    return load(HERE)


def predict(rows):
    """Return one numeric score dictionary per valid task/texts/drafts triple, in order."""
    if not isinstance(rows, (tuple, list)):
        raise TypeError("A list of valid input records is required")
    if not rows:
        return []
    model, basis = frozen()
    x, names = matrix(extract(rows), basis)
    result = score(x, names, model)
    return [{k: float(v[i]) for k, v in result.items()} for i in range(len(rows))]
