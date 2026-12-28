"""Submission checks require the full research checkout, but no model or private data."""

from pathlib import Path
import hashlib
import json
import subprocess
import sys
from zipfile import ZipFile

import pytest

from .arxiv import assemble, metadata
from .supplement import without_brand

STUDY = Path(__file__).resolve().parents[1]
ROOT = STUDY.parents[1]


def test_reader_condition_matches_sealed_program():
    files = json.loads((STUDY / "manifests/commitment.json").read_text())["files"]
    for name in ("studies/drafts/prompts.py", "studies/review_or_resample/engine/slot_wire.py"):
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == files[name]
    # Isolate the original short module names from the other study imports.
    check = r"""
import sys
sys.path[:0] = ['studies/review_or_resample/engine', 'studies/drafts']
from slot_wire import plans
from prompts import FORMAT, READER

draft = "The row is present.\nVERDICT YES"
row = {"id": "a" * 64, "task": "Check this row.", "advice": [draft] * 12}
for model in ("gemma", "mistral", "llama"):
    messages = {k: text for k, text, seed in plans(row, model, "evaluation")}
    base = READER + "\n\n" + row["task"]
    assert messages.pop("blind") == base + "\n\n" + FORMAT
    assert len(messages) == 12
    assert set(messages.values()) == {base + "\n\nAnonymous advice:\n" + draft + "\n\n" + FORMAT}
"""
    subprocess.run([sys.executable, "-I", "-c", check], cwd=ROOT, check=True)


def test_main_file_and_metadata():
    with ZipFile(STUDY / "report/source.zip") as z:
        tex, graphics = assemble(z)
        assert set(graphics) == {name for name in z.namelist() if name.endswith(".pdf")}
    assert tex.count(r"\documentclass") == 1
    assert "figures/#2" not in tex and "anonymous draft block" in tex
    assert "Both conditions used the same instructions" in tex
    assert "The advice condition changes both content and instructions." not in tex
    assert "Authors\nAdam Lin\n" in metadata(tex)
    assert "On a writer (OLMo)" in metadata(tex)
    assert "OpenAI Codex" in tex and "third-party replication" in tex
    assert "Roundtable" in tex and "earlier exploratory study" in tex
    assert "R5 review" in tex and "R6 control" in tex
    for bad in ("curly ’", "x" * 1921, r"\custommacro"):
        with pytest.raises(ValueError, match="metadata"):
            metadata(tex.replace(r"\begin{abstract}", r"\begin{abstract}" + bad))


def test_reader_copy_removes_project_url():
    text = (STUDY / "publication/tex/repro.tex").read_bytes()
    assert b"adamlin1009" in text
    redacted = without_brand("repro.tex", text)
    assert b"adamlin1009" not in redacted
    assert b"R5 review" in redacted and b"R6 control" in redacted
    assert b"Both conditions used the same instructions" in redacted
