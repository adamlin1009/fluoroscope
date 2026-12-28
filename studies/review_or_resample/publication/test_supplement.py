from pathlib import Path

import pytest

from .evidence import ROOT
from .supplement import files, without_brand


def test_static_allowlist():
    paths = [p.relative_to(ROOT) for p in files()]
    assert len(paths) == len(set(paths))
    legacy = {
        Path("studies/draft_eval/report/tables") / f"{name}.csv"
        for name in ("original", "adaptive", "policies")
    }
    assert legacy <= set(paths)
    assert all(
        p in legacy
        or p.parts[:2] in (("studies", "review_or_resample"), ("studies", "review_value"))
        for p in paths
    )
    assert all(
        ("private" not in p.parts and "keys" not in p.parts and "artifacts" not in p.parts)
        for p in paths
    )
    assert not any(p.suffix in (".jsonl", ".safetensors", ".pt", ".gz") for p in paths)
    assert all(p.parent.name == "example" for p in paths if p.suffix == ".ndjson")
    assert Path("studies/review_value/predictor/coefficients.json") in paths
    assert Path("studies/review_or_resample/analysis.py") in paths


def test_identity_removal():
    article = b'<a href="https://github.com/name/repo">Code</a>Fluoroscope'
    assert without_brand("article.html", article) == b"Review study"
    assert without_brand("article.html", b"Review or Resample?") == b"Review study"
    assert b"fluoroscope" not in without_brand("pyproject.toml", b"fluoroscope-review-decision")
    assert without_brand("paper.tex", b"No name") == b"No name"
    with pytest.raises(ValueError):
        without_brand("paper.tex", b"Accidental path /home/name")


def test_author_credit_is_public_only():
    templates = Path(__file__).parent
    for path in (templates / "tex/layout.tex", templates / "article.html"):
        public = path.read_bytes()
        assert b"Adam Lin" in public
        blinded = without_brand(path.name, public)
        assert b"Anonymous author" in blinded
        assert b"Adam Lin" not in blinded
    with pytest.raises(ValueError):
        without_brand("elsewhere.tex", b"Adam~Lin")
