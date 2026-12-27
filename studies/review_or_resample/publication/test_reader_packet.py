"""Regressions found by rebuilding the extracted reviewer packet independently."""

import re

from .supplement import ROOT, X, V, HERE, files, reader_links, without_brand


def test_reader_dependencies_are_shipped(tmp_path):
    included = list(files())
    assert len(included) == len(set(included))
    assert {
        root / file for root in (X, V) for file in ("estimands.md", "preregistration.md")
    } <= set(included)
    assert {
        HERE / "validation" / f"{stem}.py"
        for stem in ("__init__", "quotas", "interface", "assignments")
    } <= set(included)
    for path in included:
        assert path.is_file()
        dest = tmp_path / path.relative_to(ROOT)
        dest.parent.mkdir(exist_ok=True, parents=True)
        if path.suffix in (".md", ".tex", ".bib", ".html"):
            dest.write_bytes(without_brand(path.name, path.read_bytes()))
        else:
            dest.touch()
    for site in tmp_path.rglob("*.md"):
        copy = reader_links(tmp_path, site)
        # The example must still link to the protocols and independent checks.
        if site.name == "external.md":
            assert copy == site.read_text()
        for url in re.findall(r"\]\(([^)\n]+)\)", copy):
            if url.startswith(("http://", "https://", "#")):
                continue
            local = (site.parent / url.split("#")[0]).resolve()
            assert local.is_relative_to(tmp_path.resolve())
            assert local.exists(), url


def test_missing_link_becomes_its_label(tmp_path):
    d = tmp_path / "d"
    d.mkdir()
    p = d / "page.md"
    p.write_text("[Kept](../d) [Scope](gone.md) [More](https://example.org/) [Memo](#a)")
    assert reader_links(tmp_path, p) == "[Kept](../d) Scope [More](https://example.org/) [Memo](#a)"
