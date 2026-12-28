"""Package this study's generated source for arXiv. Runs locally and never submits."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

DIRECTIVES = {
    "spec_version": 1,
    "texlive_version": 2025,
    "process": {"compiler": "xelatex"},
    "sources": [{"filename": "paper.tex", "usage": "toplevel"}],
}
TEX = ["xelatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", "paper.tex"]
INPUT = re.compile(r"^\\input\{([a-z0-9]+)\}$", re.M)
ART = re.compile(r"^\\art\[([ht]+)\]\{([a-z]+)\}\{(.+)\}$", re.M)


def assemble(source: ZipFile):
    """Make the root and figure dependencies explicit for the submission parser."""
    seen = set()

    def include(stem):
        if stem in seen:
            raise ValueError(f"Repeated input {stem}")
        seen.add(stem)
        return INPUT.sub(lambda m: include(m[1]), source.read(stem + ".tex").decode().rstrip())

    tex = include("paper")
    tex = re.sub(r"\\newcommand\{\\art\}.*?\\end\{figure\}\}\n", "", tex, count=1, flags=re.S)
    # Libertine loads fontspec implicitly under XeTeX. Declare it for engine detection.
    tex = tex.replace(r"\usepackage[tt=false]", "\\usepackage{fontspec}\n\\usepackage[tt=false]")
    figures = {}

    def figure(match):
        pos, name, caption = match.groups()
        path = f"figures/{name}.pdf"
        figures[path] = source.read(path)
        return (
            rf"\begin{{figure}}[{pos}]\centering"
            "\n"
            rf"\includegraphics[width=\linewidth]{{{path}}}"
            "\n"
            rf"\caption{{{caption}}}\label{{fig:{name}}}\end{{figure}}"
        )

    tex = ART.sub(figure, tex) + "\n"
    if len(figures) != 11 or tex.count(r"\includegraphics") != 11 or r"\art[" in tex:
        raise ValueError("Expected all eleven explicit figure references")
    if not tex.startswith(r"\documentclass") or r"\input{" in tex or "[[" in tex:
        raise ValueError("Incomplete manuscript")
    return tex, figures


def field(tex, pattern):
    matches = re.findall(pattern, tex, re.S)
    if len(matches) != 1:
        raise ValueError(f"Expected one field matching {pattern}")
    return matches[0]


def metadata(tex):
    title = field(tex, r"\\title\{([^{}]+)\}")
    author = field(tex, r"\\newcommand\{\\reportauthor\}\{([^{}]+)\}")
    abstract = field(tex, r"\\begin\{abstract\}(.+?)\\end\{abstract\}")
    abstract = " ".join(abstract.replace(r"\ensuremath{-}", "-").replace(r"\%", "%").split())
    if not (title + author + abstract).isascii() or len(abstract) > 1920 or "\\" in abstract:
        raise ValueError("Review arXiv metadata for unsupported markup or length")
    if author != "Adam Lin" or "must verify claims" in tex:
        raise ValueError("Expected the credited submission manuscript")
    return f"Title\n{title}\n\nAuthors\n{author}\n\nAbstract\n{abstract}\n"


def run(folder, command):
    env = dict(os.environ, SOURCE_DATE_EPOCH="1798416000", TZ="UTC")
    job = subprocess.run(
        command, cwd=folder, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env
    )
    if job.returncode:
        raise RuntimeError(job.stdout[-1800:].decode(errors="replace"))


def package(source, output):
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError("Choose a fresh output folder")
    with tempfile.TemporaryDirectory() as tmp, ZipFile(source) as archive:
        root = Path(tmp)
        tex, files = assemble(archive)
        meta = metadata(tex)
        files["paper.tex"] = tex.encode()
        files["00README.json"] = (json.dumps(DIRECTIVES, indent=2) + "\n").encode()
        for name, content in files.items():
            (root / name).parent.mkdir(exist_ok=True)
            (root / name).write_bytes(content)
        for name in ("references.bib", "updates.bib"):
            (root / name).write_bytes(archive.read(name))
        run(root, TEX)
        run(root, ["bibtex", "paper"])
        if "Warning--" in (root / "paper.blg").read_text():
            raise ValueError("Check BibTeX warnings")
        files["paper.bbl"] = (root / "paper.bbl").read_bytes()
        if files["paper.bbl"].count(rb"\bibitem[") != 43:
            raise ValueError("Review the bibliography against the audited 43 entries")
        bundle = root / "review-or-resample-arxiv.zip"
        with ZipFile(bundle, "w") as upload:
            for name, content in sorted(files.items()):
                if any(t in content for t in (b"/Users/", b"/var/folders/", b"file://")):
                    raise ValueError(f"Private path in {name}")
                entry = ZipInfo(name, (2026, 12, 28, 0, 0, 0))
                entry.external_attr = 0o100644 << 16
                upload.writestr(entry, content, compress_type=ZIP_DEFLATED)
        clean = root / "check"
        with ZipFile(bundle) as uploaded:
            uploaded.extractall(clean)
        for _ in range(3):
            run(clean, TEX)
        log = (clean / "paper.log").read_text(errors="replace")
        problems = [
            s
            for s in log.splitlines()
            if re.search(
                r"undefined|Overfull \\[hv]box|Missing character|multiply defined|Rerun to get|LaTeX Warning:",
                s,
                re.I,
            )
        ]
        if problems:
            raise ValueError(problems[:12])
        pages = field(log, r"Output written on paper\.pdf \((\d+) pages")
        meta += (
            "\nSuggested primary category\ncs.CL (Computation and Language)\n"
            f"\nComments\n{pages} pages, 11 figures. Code and aggregate results at "
            "https://github.com/adamlin1009/review-or-resample/tree/v1.0.0\n"
        )
        output.mkdir(exist_ok=True, parents=True)
        (output / bundle.name).write_bytes(bundle.read_bytes())
        (output / "preview.pdf").write_bytes((clean / "paper.pdf").read_bytes())
        (output / "metadata.txt").write_text(meta, encoding="ascii")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="source.zip from the corrected public build")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    package(args.source, args.output)
