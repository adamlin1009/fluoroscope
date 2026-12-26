"""Validate archival exports and optionally compare pixels across local replays."""

import argparse
from pathlib import Path

from PIL import Image

NAMES = {
    "committee": ("committee",),
    "reward": ("safety", "fixed"),
    "transfer": ("transfer",),
    "dissent": ("exceptions", "labels"),
    "monotone": ("comparison", "information", "cost"),
    "local-information": ("limits", "decisions"),
}


def check(folder, name, compare=None):
    pdf = (folder / (name + ".pdf")).read_bytes()
    if (
        not pdf.startswith(b"%PDF")
        or b"/FontFile2" not in pdf
        or b"/Subtype /Type3" in pdf
        or b"/Subtype /Image" in pdf
    ):
        raise ValueError(f"Invalid vector export for {name}")
    with Image.open(folder / (name + ".png")) as img:
        w, h = img.size
        dpi = img.info.get("dpi", (0, 0))
        if (
            img.format != "PNG"
            or (w < 3000 or h < 1200)
            or max(abs(v - 300) for v in dpi) > 0.1
        ):
            raise ValueError(f"Unexpected PNG resolution for {name}")
        if min(t[0] for t in img.getextrema()[:3]) > 100:
            raise ValueError(f"Empty PNG for {name}")
        if compare:
            with Image.open(compare / (name + ".png")) as other:
                if (
                    other.size != img.size
                    or other.mode != img.mode
                    or other.tobytes() != img.tobytes()
                ):
                    raise ValueError(f"{name} differs from the reference rendering")


def validate(out, compare_pixels=False):
    for key, names in NAMES.items():
        ref = (
            Path("docs/research")
            / ("audit-transfer" if key == "transfer" else key)
            / "figures"
        )
        for name in names:
            check(out / key / "figures", name, ref if compare_pixels else None)
    print("Verified", sum(map(len, NAMES.values())), "PDF and 300 DPI PNG pairs")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--compare-pixels", action="store_true")
    opt = p.parse_args()
    validate(opt.root, opt.compare_pixels)
