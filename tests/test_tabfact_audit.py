"""Check the manual audit replay with miniature synthetic training rows."""

from hashlib import sha256
from pathlib import Path

import pytest


@pytest.fixture
def audit(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import tabfact_audit

    return tabfact_audit


def test_sample_invariant_to_listing_order(audit, monkeypatch):
    rows = [(f"{i}.csv", j, "x", 0) for i in range(50) for j in (1, 3)]
    monkeypatch.setattr(audit, "candidates", lambda _: iter(rows))
    a = audit.sample(None)
    assert len(a) == 24
    assert all(set(indices) == {1, 3} for indices in a.values())
    rows.reverse()
    assert list(a) == list(audit.sample(None))


@pytest.mark.parametrize(
    "name,value", [("other", "1"), ("alpha", "6-1"), ("alpha", "2.0"), ("alpha", "3")]
)
def test_reject_invalid_reading(audit, name, value):
    rows = [
        ["key", "col"],
        [name, value],
        ["beta", "2"],
        ["alpha" if value == "3" else "gamma", "8"],
    ]
    with pytest.raises(ValueError):
        audit.verify(rows, "alpha has more than beta", (1, 2, 1, 2, ">"))


def test_replay(audit, monkeypatch, tmp_path):
    data = b"nation#total\nalpha#2.50\nbeta#10\n"
    folder = tmp_path / "tables"
    folder.mkdir()
    path = folder / "x.csv"
    path.write_bytes(data)
    monkeypatch.setattr(audit, "DIGEST", sha256(data).hexdigest())
    monkeypatch.setattr(
        audit, "READINGS", {(1, 0): (1, 2, 1, 2, ">"), (1, 1): (1, 2, 1, 2, "<")}
    )
    monkeypatch.setattr(audit, "REJECT", {"indirect": {1: [2]}})
    items = {
        0: ("alpha has more than beta", 0),
        1: ("alpha has less than beta", 1),
        2: ("other", 1),
    }
    selected = {"x.csv": items}
    assert list(audit.audit(tmp_path, selected)) == [[1, 3, 1, 1, 1, 1]]
    items[0] = (items[0][0], 1)
    with pytest.raises(ValueError, match="Label disagreement"):
        list(audit.audit(tmp_path, selected))
    del items[0]
    with pytest.raises(ValueError, match="partition"):
        list(audit.audit(tmp_path, selected))
    path.write_bytes(data + b" ")
    with pytest.raises(ValueError, match="table bytes"):
        list(audit.audit(tmp_path, selected))
