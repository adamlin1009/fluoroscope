"""Size a potential source population. Fetch only metadata, IDs and categories."""

import argparse
import csv
import hashlib
import io
import struct
from pathlib import Path
from tempfile import TemporaryFile
from xml.etree import ElementTree

import httpx
import pyarrow.parquet as pq

REV = "ec84d740ee21a502ebaa330dc450d777d5b027a8"
MANIFEST = "caf35e512552c93a308971671230ffd01177fcf7bcf56d8827a92104a292f144"
BASE = "https://huggingface.co/datasets/scholarweave/arxiv-latex"
SUBJECTS = {"cs.AI", "cs.CL", "cs.CV", "cs.LG", "stat.ML"}


def partitions(data):
    if hashlib.sha256(data).hexdigest() != MANIFEST:
        raise ValueError("Wrong ScholarWeave manifest")
    files = {row.findtext("filename"): row for row in ElementTree.fromstring(data)}
    for i in range(45, 51):
        name = f"arxiv_part_{i:04}.parquet"
        row = files[name]
        yield (
            name,
            int(row.findtext("size")),
            int(row.findtext("num_items")),
            row.findtext("yymm"),
        )


def get_range(client, url, size, start, length):
    if not (0 <= start < size and 0 < length <= min(size - start, 16_000_000)):
        raise ValueError("Unexpected byte range")
    interval = f"{start}-{start + length - 1}"
    headers = {"Range": "bytes=" + interval, "Accept-Encoding": "identity"}
    with client.stream("GET", url, headers=headers) as response:
        response.raise_for_status()
        if (
            response.status_code != 206
            or response.headers.get("Content-Range") != f"bytes {interval}/{size}"
        ):
            raise ValueError("Archive does not support the requested range")
        data = response.read()
        if len(data) != length:
            raise ValueError("Truncated range")
        return data


def scan(folder, client, filename, size, n, month):
    url = f"{BASE}/resolve/{REV}/{filename}"

    def get(offset, length):
        dest = folder / f"{filename}.{offset}-{length}"
        if not dest.exists():
            dest.write_bytes(get_range(client, url, size, offset, length))
        data = dest.read_bytes()
        if len(data) != length:
            raise ValueError("Invalid cached range")
        return data

    length, magic = struct.unpack("<I4s", get(size - 8, 8))
    if magic != b"PAR1":
        raise ValueError("Bad Parquet trailer")
    footer = get(size - 8 - length, length + 8)
    meta = pq.read_metadata(io.BytesIO(b"PAR1" + footer))
    if meta.num_rows != n:
        raise ValueError("Manifest row count mismatch")
    selected = ["id", "categories"]
    total_bytes = length + 16
    latex_bytes = 0
    # Sparse temporary file. No HTTP requests for pages of article text.
    with TemporaryFile() as f:
        f.write(b"PAR1")
        f.seek(size - len(footer))
        f.write(footer)
        for j in range(meta.num_row_groups):
            group = meta.row_group(j)
            for c in range(group.num_columns):
                column = group.column(c)
                if column.path_in_schema == "latex":
                    latex_bytes += column.total_compressed_size
                if column.path_in_schema not in selected:
                    continue
                start = column.dictionary_page_offset or column.data_page_offset
                f.seek(start)
                f.write(get(start, column.total_compressed_size))
                total_bytes += column.total_compressed_size
        f.flush()
        table = pq.ParquetFile(f).read(columns=selected)
    ids = table["id"].to_pylist()
    if set(ids) != {f"{month}.{i:05}" for i in range(1, n + 1)}:
        raise ValueError("Incomplete or duplicated IDs")
    categories = table["categories"].to_pylist()
    hits = sum(bool(SUBJECTS.intersection(row.split())) for row in categories)
    digest = hashlib.sha256()
    for ident, cats in zip(ids, categories, strict=True):
        digest.update(f"{ident}\t{cats}\n".encode())
    return [
        month,
        filename,
        n,
        hits,
        size,
        latex_bytes,
        total_bytes,
        digest.hexdigest(),
    ]


def main(folder):
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    manifest = folder / "scholarweave.xml"
    with httpx.Client(follow_redirects=True, timeout=40) as client:
        if not manifest.exists():
            r = client.get(f"{BASE}/raw/{REV}/arxiv_parquet_manifest.xml")
            r.raise_for_status()
            manifest.write_bytes(r.content)
        rows = []
        for item in partitions(manifest.read_bytes()):
            row = scan(folder, client, *item)
            print(*row[:4], flush=True)
            rows.append(row)
        with (folder / "population.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(
                [
                    "month",
                    "partition",
                    "papers",
                    "subject_match",
                    "file_bytes",
                    "latex_compressed_bytes",
                    "requested_bytes",
                    "id_categories_sha256",
                ]
            )
            writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    main(parser.parse_args().cache)
