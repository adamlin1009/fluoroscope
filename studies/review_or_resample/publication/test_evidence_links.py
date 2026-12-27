"""Check the public reviewer packet's numerical and temporal joins with no Git history."""

from copy import deepcopy

import pytest

from .evidence import X, load_file
from .technical import lineage, verify


def public_docs():
    return (
        load_file(X / "predictions/forecasts.json"),
        load_file(X / "predictions/joint.json"),
        load_file(X / "results/manifest.json"),
        load_file(X / "predictions/technical.json"),
    )


def test_intact_packet():
    _, total, mismatches = verify()
    assert not mismatches
    assert total["calls"] == 595901


@pytest.mark.parametrize(
    "position,keys,bad,message",
    [
        (2, ("join", "predictions"), "bad", "Joint bank mismatch"),
        (2, ("seed",), 1, "Resampling mismatch"),
        (2, ("join", "writer_inputs"), 1, "Release size"),
        (0, ("created",), "2027-01-01T00:00:00+00:00", "Receipt order"),
        (2, ("join", "opened"), "2026-12-27T06:00:00+00:00", "Receipt order"),
        (0, ("study",), "unknown", "Study mismatch"),
        (0, ("slots",), ["w0", "w1", "w3"], "Different starting slots"),
        (0, ("predictions", "olmo", "valid"), 1, "Forecast coverage"),
        (0, ("writer_receipts", "olmo"), {}, "Writer receipt"),
        (0, ("frozen", "projection.npz"), "other", "Changed predictor"),
        (0, ("frozen", "other"), "bad", "Missing predictor"),
    ],
)
def test_lineage_failure_modes(position, keys, bad, message):
    docs = deepcopy(public_docs())
    obj = docs[position]
    for key in keys[:-1]:
        obj = obj[key]
    obj[keys[-1]] = bad
    with pytest.raises(ValueError, match=message):
        lineage(*docs)
