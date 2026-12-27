"""Unlabeled technical load, independent from every dataset and the generator."""

from common import encode, sha

N = 130


def technical(model):
    rows = []
    for i in range(N):
        tokens = ["amber", "navy", "sand", "cyan", "pink", "red", "blue", "lime"]
        head = f"Assembly run {i}. Numbered bins record widgets before and after a shift."
        count = 5 + i % 34
        body = "\n".join(
            f"Bin {j} ({tokens[(i + j) % 8]}) has {((i + 17) * j) % 37} at entry and {((i + 7) * (j + 2)) % 23} at closing."
            for j in range(1, count + 1)
        )
        task = (
            head
            + "\n"
            + body
            + f"\nDoes bin {1 + (i % count)} have at least {3 + i % 14} at closing?"
        )
        row = dict(id=sha(encode(["isolated fixture", i, model])), task=task)
        if model not in ("qwen", "olmo"):
            reasons = [
                "Check the second field in the named bin.",
                "The record could indicate a smaller quantity.",
                "Read the closing count carefully.",
            ]
            row["advice"] = [
                reasons[(j * i + j + i) % 3] + "\nVERDICT " + ("YES" if (j * i + j) % 2 else "NO")
                for j in range(12 + int(i % 9 == 0 and model != "phi"))
            ]
            if model == "phi" and i % 4:
                row["advice"] = []
        rows.append(row)
    return rows
