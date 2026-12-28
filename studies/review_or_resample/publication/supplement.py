"""Build a reader package from explicitly named, committed, public files only.

The edited names are presentation labels. A public preprint and unique results
can still identify an author. Do not describe this as anonymous data.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import subprocess
import tempfile

from .evidence import ROOT, X, V, HERE, SOURCES

README = """# Predicting the value of external review

This supplement accompanies the manuscript and appendix. It requires no account
or model. The two predeclared signed comparisons use different denominators.
The estimates share a generation bank. Read the sign, interval, coverage and
cost of each before making a deployment decision.

## Verify

Use the root of this folder. Check the manifest with `shasum -a 256 -c SHA256SUMS`
or `sha256sum -c SHA256SUMS`. Python 3.12 with the standard library is sufficient
for these calculations.

```sh
python3 -m studies.review_or_resample.publication.technical
python3 -m studies.review_or_resample.publication.checks
python3 -m studies.review_or_resample.publication.replication
python3 -m studies.review_or_resample.publication.counts
python3 -m studies.review_or_resample.publication.loss
```

The first verifies opportunities, skipped calls, retries, verdict availability,
costs and the reported forecast and technical digests. The second reconstructs
the signed effects, verifies matched selection counts and checks the empirical
bootstrap standard error for the first comparison. The remaining checks verify
three earlier public summary tables by hash, check denominator counts and
reconstruct the two endpoints of each loss comparison. The input files with the
extension .xz are LZMA-compressed JSON.

## Rebuild

Install uv and use Python 3.12. For the article PDF install Tectonic (tested
with 0.17.0). The first run may download Python packages and TeX support files.
Without Tectonic, add `--without-paper`. This skips compilation. The numerical
tables, vector figures, typesetting sources and interactive HTML still build.
No job submission or access to a generation archive is required.

```sh
d=studies/review_or_resample
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
uv run --project "$d" --locked --python 3.12 python -m pytest -q \
  "$d/tests" studies/review_value/tests "$d/publication"
bash "$d/publication/reproduce.sh" --out rebuilt
```

Open `rebuilt/index.html` with an offline browser. The linked PDF includes the
two protocols, mathematical details and supplementary tables. The CSV files in
`tables.zip` have a dictionary. `reported_numbers.csv` traces result prose to
aggregate fields with units and hashes. The directory `studies/review_value`
contains fitted score functions, evaluation code and independent scoring checks.
`studies/review_or_resample/publication/external.md` describes an
invented four-input example and how to run a comparison on another task.

## Scope

Both study folders contain reading copies of the preregistrations and decision
rules. The comparison of costs for deferring in publication/loss.md was added
after outcomes were available. It is exploratory. Cross-references outside the
package are printed as text. These copies cannot establish commitment times.

The package contains the public numerical evidence, source of the main
estimators, tests and fitted decision rules. It omits raw prompts, real item
outputs, per-item predictions and labels, older private experiments, survey
materials and the cloud execution environment. The exercise reproduces calculations on
the published aggregates.
Generation, verification from source-level records, complete label joins and
exact resampling need the private archive. The internal-state figure uses the
frozen development summaries. Per-case recovery and alternative reference analyses
are sensitivity checks conditional on the observed banks.

The bylines, virtual package name, article branding and document links were adjusted
for this review copy. Full Git history and the code for dispatch and label isolation
remain in the public project. Source-level anonymity cannot be guaranteed.
The investigator directed the research. AI systems assisted with development,
analysis, adversarial checks and writing. These are not independent human audits.
"""


def files():
    """No globs for data or new code. Expand only audited study files."""
    for table in ("original", "adaptive", "policies"):
        yield ROOT / "studies/draft_eval/report/tables" / f"{table}.csv"
    for name in (
        "preregistration.md estimands.md costs.md explanation.md "
        "analysis.py policy_cost.py recount.py explanation.py public_check.py "
        "gold_sensitivity.py stint_analysis.py precision.py reference/six_draw.py "
        "reference/check_changes.py pyproject.toml uv.lock"
    ).split():
        yield X / name
    for stem in "analysis policy_cost recount explanation gold_sensitivity public_check".split():
        yield X / "tests" / f"test_{stem}.py"
    for (
        stem
    ) in "audit_routing evaluation theory perturbations predictor predictor_training".split():
        yield V / "tests" / f"test_{stem}.py"
    for name in (
        "preregistration.md estimands.md development.md theory.md perturbations.md "
        "audit_routing.py perturbations.py theory.py references.bib evaluation/__init__.py "
        "evaluation/bank.py evaluation/ranking.py evaluation/resampling.py evaluation/schema.py "
        "evaluation/tables.py predictor/__init__.py predictor/archive.py predictor/fit.py "
        "predictor/report.py predictor/features.py predictor/runtime.py predictor/train.py "
        "predictor/coefficients.json predictor/projection.npz whitebox/results/layers.csv "
        "whitebox/results/gain.csv"
    ).split():
        yield V / name
    for (
        name
    ) in "counts.json timing.json calibration.csv routing.csv estimation.csv tuning.json".split():
        yield V / "predictor/validation" / name
    for name in (
        "__init__.py build.py tables.py web.py manuscript.py figures.py checks.py "
        "replication.py earlier.json reading.json dictionary.md evidence.py reproduce.sh article.html reader.js "
        "measures.txt trace.py technical.py external.py external.md cautions.py "
        "loss.md loss.py test_loss.py counts.py test_evidence_links.py "
        "validation/__init__.py validation/assignments.py validation/interface.py validation/quotas.py "
        "test_external.py test_cautions.py test_trace.py test_diagnostics.py diagnostics.py "
        "example/starts.ndjson example/observations.ndjson example/references.ndjson"
    ).split():
        yield HERE / name
    for stem in (
        "abstract acquisition audits comparison design edits implications intro layout morecalls "
        "outcomes panelnotes paper predictors probenotes proofs protocol related repro robustness "
        "routenotes routing sources whitebox worldnotes"
    ).split():
        yield HERE / "tex" / (stem + ".tex")
    yield HERE / "tex/updates.bib"
    for key, loc in SOURCES.items():
        suffix = ".json" if key.startswith("audit_") else ".json.xz"
        yield (X if loc == "x" else V) / "results" / (key + suffix)
    for name in (
        "results/manifest.json results/compute.json results/diagnostics.json "
        "results/primary_totals.json results/denominators.json results/loss.json results/raw_audit.json "
        "predictions/technical.json predictions/forecasts.json predictions/joint.json"
    ).split():
        yield X / name


def without_brand(name, data):
    if name == "repro.tex":
        data = re.sub(
            rb"\\href\{https://github\.com/adamlin1009/review-or-resample/[^{}]+\}\{([^{}]+)\}",
            rb"\1",
            data,
        )
    if name in ("layout.tex", "article.html"):
        data = data.replace(b"Adam Lin", b"Anonymous author")
    if name in ("pyproject.toml", "uv.lock"):
        data = data.replace(b"fluoroscope-review-decision", b"fm-review-decision")
    elif name == "article.html":
        data = re.sub(rb'<a href="https://github.com/[^"]+">[^<]+</a>', b"", data)
        for brand in (b"Fluoroscope", b"Review or Resample?"):
            data = data.replace(brand, b"Review study")
    if name in ("article.html", "pyproject.toml", "uv.lock") or name.endswith(
        (".tex", ".md", ".bib")
    ):
        if re.search(
            rb"(?i)(fluoroscope|adamlin1009|adam[\s~]+lin\b|/(?:Users|home|var/folders)/|[a-z]:\\Users\\)",
            data,
        ):
            raise ValueError("Check attribution or local path in " + name)
    return data


def reader_links(root: Path, document: Path):
    """Retain local links only when their target is actually packaged."""
    base = root.resolve()

    def keep(match):
        title, url = match.groups()
        if url.startswith(("https://", "http://", "#")):
            return match.group()
        file = (document.parent / url.split("#")[0]).resolve()
        if file.is_relative_to(base) and file.exists():
            return match.group()
        return title

    return re.sub(r"\[([^\]\n]+)\]\(([^)\n]+)\)", keep, document.read_text())


def create(out: Path):
    from .build import archive
    from .provenance import audit

    audit()
    with tempfile.TemporaryDirectory(prefix="review-copy-") as d:
        root = Path(d)
        indexed = {}
        for source in files():
            key = source.relative_to(ROOT).as_posix()
            if key in indexed:
                raise ValueError("Duplicate file " + key)
            data = subprocess.check_output(["git", "show", "HEAD:" + key], cwd=ROOT)
            if source.read_bytes() != data:
                raise ValueError("Commit changes first " + key)
            dest = root / key
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(without_brand(source.name, data))
            indexed[key] = dest
        readme = root / "README.md"
        readme.write_text(README)
        indexed[readme.name] = readme
        for dest in indexed.values():
            if dest.suffix == ".md":
                dest.write_text(reader_links(root, dest))
        digests = root / "SHA256SUMS"
        digests.write_text(
            "".join(
                f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {key}\n"
                for key, f in sorted(indexed.items())
            )
        )
        indexed[digests.name] = digests
        payload = archive(indexed)
        with out.open("xb") as f:
            f.write(payload)
        print("Archived", len(indexed), "files", hashlib.sha256(payload).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path, help="Fresh local ZIP path for the review copy")
    create(p.parse_args().output)
