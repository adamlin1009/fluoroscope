"""One-way publication build. No model, credentials, prompt, private label or network API."""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import zipfile

from . import counts, figures, loss, tables, trace, web
from .evidence import HERE, V, Evidence, load, load_file
from .manuscript import manuscript

DATE = (2026, 12, 27, 0, 0, 0)


def archive(files):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for name, file in sorted(files.items()):
            info = zipfile.ZipInfo(name, DATE)
            info.external_attr = 0o100644 << 16
            info.create_system = 3
            z.writestr(info, file.read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=8)
    return buf.getvalue()


def compile_paper(source, compiler, offline):
    cmd = [compiler, "--untrusted", "--keep-logs", "-k"]
    if offline:
        cmd += ["--only-cached"]
    env = {**os.environ, "SOURCE_DATE_EPOCH": "1798329600", "TZ": "UTC"}
    p = subprocess.run(
        cmd + ["paper.tex"],
        cwd=source,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    logpath = source / "paper.log"
    if p.returncode or not logpath.exists():
        raise RuntimeError(p.stdout[-2400:])
    log = logpath.read_text(errors="replace")
    problems = [
        x
        for x in log.splitlines()
        if re.search(
            r"(undefined (references|citations)|multiply defined|Missing character|Overfull \\[hv]box)",
            x,
            re.I,
        )
    ]
    problems += [
        x for x in (source / "paper.blg").read_text().splitlines() if x.startswith("Warning--")
    ]
    if problems:
        raise RuntimeError("\n".join(problems[:20]))
    return source / "paper.pdf"


def verify_no_links(raw):
    forbidden = (b"/Users/", b"/var/folders/", b"file://", b"data:application/octet-stream")
    if any(x in raw for x in forbidden):
        raise ValueError("Unexpected private link")


def materials(e: Evidence, folder: Path, copy, *, compiler=None, offline=False, png=False):
    draft = folder / "tex"
    table = folder / "tables"
    out = folder / "public"
    out.mkdir(parents=True, exist_ok=True)
    draft.mkdir(parents=True, exist_ok=True)
    counts = tables.export(e, table)
    shutil.copyfile(HERE / "dictionary.md", table / "README.md")
    print("Exported", len(counts), "analysis tables", flush=True)
    formats = ("pdf", "png") if png else ("pdf",)
    figures.render(e, draft / "figures", formats=formats)
    for file in (HERE / "tex").iterdir():
        if file.suffix in (".tex", ".bib"):
            shutil.copyfile(file, draft / file.name)
    shutil.copyfile(V / "references.bib", draft / "references.bib")
    shutil.copyfile(V / "whitebox/results/replay.pdf", draft / "figures/replay.pdf")
    manuscript(e, draft, table)
    copy = trace.trace(e, draft, copy, table)
    inputs = {
        f.relative_to(draft).as_posix(): f
        for f in draft.rglob("*")
        if f.suffix in {".tex", ".bib", ".pdf"}
    }
    for pdf in (draft / "figures").iterdir():
        verify_no_links(pdf.read_bytes())
        (out / "figures").mkdir(exist_ok=True)
        shutil.copyfile(pdf, out / "figures" / pdf.name)
    for entry in inputs.values():
        verify_no_links(entry.read_bytes())
    web.render(e, out / "index.html", copy)
    verify_no_links((out / "index.html").read_bytes())
    shutil.copyfile(table / "reported_numbers.csv", out / "reported_numbers.csv")
    (out / "tables.zip").write_bytes(archive({x.name: x for x in table.iterdir()}))
    for stem in ("review_or_resample", "value_or_risk"):
        shutil.copyfile(table / (stem + ".csv"), out / (stem + ".csv"))
    if compiler:
        pdf = compile_paper(draft, compiler, offline)
        verify_no_links(pdf.read_bytes())
        shutil.copyfile(pdf, out / pdf.name)
    (out / "source.zip").write_bytes(archive(inputs))
    with (out / "SHA256SUMS").open("w", encoding="utf-8") as f:
        for file in sorted(out.rglob("*")):
            if not file.is_file() or file.name == "SHA256SUMS":
                continue
            h = hashlib.sha256(file.read_bytes()).hexdigest()
            print(h, file.relative_to(out).as_posix(), sep="  ", file=f)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Default to a fresh folder under build/")
    parser.add_argument("--png", action="store_true", help="Also export 300 dpi plot rasters")
    parser.add_argument("--cached", action="store_true", help="Use only cached Tectonic resources")
    parser.add_argument("--without-paper", action="store_true", help="Omit PDF compilation only")
    args = parser.parse_args()
    compiler = None
    if not args.without_paper:
        compiler = shutil.which(os.environ.get("TECTONIC", "tectonic"))
        if not compiler:
            parser.error("Install Tectonic or pass --without-paper to omit manuscript compilation.")
    if args.out is None:
        base = HERE / "build"
        base.mkdir(exist_ok=True)
        args.out = Path(tempfile.mkdtemp(prefix="review-", dir=base))
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("Choose a new output directory to preserve an existing build.")
    e = load()
    counts.verify(e)
    loss.validate(e, load_file(loss.OUT))
    copy = json.loads((HERE / "reading.json").read_text())
    with tempfile.TemporaryDirectory(prefix="review-report-") as tmp:
        final = materials(e, Path(tmp), copy, compiler=compiler, offline=args.cached, png=args.png)
        shutil.copytree(final, args.out, dirs_exist_ok=True)
    print("Verified aggregate receipts and built", args.out)


if __name__ == "__main__":
    main()
