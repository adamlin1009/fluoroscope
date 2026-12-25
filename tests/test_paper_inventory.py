"""Synthetic examples for source sizing. The public datasets are not needed."""

import importlib
from pathlib import Path

import pytest


@pytest.fixture
def sources(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("arxiv_table_inventory"), importlib.import_module(
        "sem_tab_inventory"
    )


def test_numerical_grid(sources):
    arxiv, _ = sources
    text = r"""\begin{tabular}{l|rrr}
    \toprule
    Method & Speed & Score & Ratio \\
    \midrule
    Cat & \textbf{2.5} & $0.5$ & 80\% \\
    Dog & 3 & .4 & 40\% \\
    \bottomrule
    \end{tabular}"""
    assert arxiv.candidate(arxiv.grid(text))
    for old, new in [
        ("Dog", "Cat"),
        ("Speed", "Ratio"),
        ("40", "80"),
        ("3 &", "1 &"),
        ("40\\%", "40"),
        ("3 &", "3 ms &"),
    ]:
        assert not arxiv.candidate(arxiv.grid(text.replace(old, new)))
    assert not arxiv.grid(text.replace("Dog", "Dog & Wolf"))
    assert not arxiv.grid(text.replace("Cat", r"\multicolumn{1}{l}{Cat}"))
    assert not arxiv.grid(text + text)


def test_document_scope_and_rejected_files(sources, tmp_path):
    arxiv, sem = sources
    assert not sem.shapes(b"<document/>")
    assert sem.shapes(
        b'<document><table><row><cell row-end="2" col-end="4"/></row></table></document>'
    ) == [[3, 5]]
    wrong = tmp_path / "other"
    wrong.write_bytes(b"fixture")
    for module in (arxiv, sem):
        with pytest.raises(ValueError, match="Expected"):
            module.inventory(wrong)


def test_sampling_and_exact_supply_bounds(sources):
    from scipy.stats import hypergeom

    audit = importlib.import_module("source_audit")
    keys = [f"2512.{i:05}_table_{j}" for i in range(audit.N) for j in (1, 2)]
    selection = audit.panel(dict.fromkeys(keys))
    assert selection == audit.panel(dict.fromkeys(reversed(keys)))
    assert len(selection) == 60 and all(len(v) == 2 for v in selection.values())
    with pytest.raises(ValueError):
        audit.panel({})
    for k in range(61):
        lo, hi = audit.remaining_interval(k)
        # Check both endpoints and the two nearest rejected totals.
        assert hypergeom.sf(k - 1, 1785, lo + k, 60) >= 0.025
        assert hypergeom.cdf(k, 1785, hi + k, 60) >= 0.025
        if lo:
            assert hypergeom.sf(k - 1, 1785, lo + k - 1, 60) < 0.025
        if hi < 1725:
            assert hypergeom.cdf(k, 1785, hi + k + 1, 60) < 0.025
        lower = hypergeom.sf(k - 1, 1785, 619 + k, 60)
        upper = hypergeom.cdf(k, 1785, 620 + k, 60)
        assert audit.decision(k) == (
            "enough" if lower < 0.025 else "short" if upper < 0.025 else "uncertain"
        )
    assert audit.decision(13) == "short" and audit.decision(14) == "uncertain"
    assert audit.decision(29) == "uncertain" and audit.decision(30) == "enough"
    with pytest.raises(ValueError):
        audit.decision(61)
    html = audit.render_table([["<script>", "Method"], ["a&b", "4"]])
    assert "<script>" not in html and "a&amp;b" in html


def test_source_screen_replay_contract(sources):
    check = importlib.import_module("check_source_screen")
    decisions = check.read_csv(check.FOLDER / "screen.csv")
    papers = {
        row["arxiv_id"].split(":")[1]: [
            row["arxiv_id"].split(":")[1] + "_table_" + n
            for n in row["candidates"].split()
        ]
        for row in decisions
    }
    examples = check.read_csv(check.FOLDER / "comparisons.csv")
    # Small fixture from the audit sheet. Replaying source hashes and cells
    # against the independent training file is a separate offline CLI check.
    grids = {}
    for item in examples:
        cols = [int(item[k]) for k in ("outer_1", "target", "outer_2")]
        a, b = int(item["row_a"]), int(item["row_b"])
        grid = [[""] * (1 + max(cols)) for _ in range(max(a, b) + 1)]
        for j, c in enumerate(cols, 1):
            grid[a][c], grid[b][c] = item[f"a{j}"], item[f"b{j}"]
        grids[item["table_id"]] = grid

    result = check.check_screen(papers, grids, decisions, examples)
    assert result["tables"] == 137 and result["papers"] == 60
    assert result["screen"] == {"exclude": 49, "candidate": 9, "unresolved": 2}
    assert result["sensitivity"][9]["remaining_95pct"] == (120, 461)
    assert result["sensitivity"][11]["remaining_95pct"] == (162, 528)
    with pytest.raises(ValueError, match="Missing comparison"):
        check.check_screen(papers, grids, decisions, examples[:-1])
    with pytest.raises(ValueError, match="duplicate"):
        check.check_screen(papers, grids, decisions, examples + examples[:1])
    first = examples[0]
    grid = grids[first["table_id"]]
    with pytest.raises(ValueError, match="location"):
        check.check_cells(dict(first, row_b="-1"), grid)
    with pytest.raises(ValueError, match="mismatch"):
        check.check_cells(dict(first, a1="0"), grid)
    grid[1][1] = "0"
    with pytest.raises(ValueError, match="opposing"):
        check.check_cells(dict(first, a1="0"), grid)


def test_source_archive_reads_only_metadata_and_named_columns(sources, tmp_path):
    import io

    import httpx
    import pyarrow
    import pyarrow.parquet as pq

    archive = importlib.import_module("source_archive")
    buf = io.BytesIO()
    pq.write_table(
        pyarrow.table(
            {
                "id": ["2606.00001", "2606.00002", "2606.00003"],
                "categories": ["cs.LG cs.AI", "math.PR", "math.ST stat.ML"],
                "latex": ["ignored"] * 3,
            }
        ),
        buf,
        row_group_size=2,
    )
    data = buf.getvalue()
    meta = pq.read_metadata(io.BytesIO(data))
    forbidden = []
    for i in range(meta.num_row_groups):
        c = meta.row_group(i).column(2)
        offset = c.dictionary_page_offset
        forbidden.append((offset, offset + c.total_compressed_size))

    requests = []

    def serve(request):
        span = request.headers["range"].removeprefix("bytes=")
        start, end = map(int, span.split("-"))
        for a, b in forbidden:
            assert end < a or start >= b
        requests.append((start, end))
        return httpx.Response(
            206,
            headers={"Content-Range": f"bytes {span}/{len(data)}"},
            content=data[start : end + 1],
        )

    with httpx.Client(transport=httpx.MockTransport(serve)) as client:
        info = archive.scan(tmp_path, client, "part.parquet", len(data), 3, "2606")
        assert info[2:4] == [3, 2] and len(requests) == 6
        assert sum(y - x + 1 for x, y in requests) == info[6]
        assert (
            archive.scan(tmp_path, None, "part.parquet", len(data), 3, "2606") == info
        )
        with pytest.raises(ValueError, match="duplicated IDs"):
            archive.scan(tmp_path, None, "part.parquet", len(data), 3, "2611")
    with (
        httpx.Client(
            transport=httpx.MockTransport(lambda _: httpx.Response(200))
        ) as client,
        pytest.raises(ValueError, match="requested range"),
    ):
        archive.get_range(client, "https://example.org/part", 10, 1, 3)
    with pytest.raises(ValueError, match="manifest"):
        list(archive.partitions(b"<empty/>"))
