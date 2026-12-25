"""Substitute one verification procedure at a time on the original papers."""

from centered_inputs import requests as centered

ARMS = ("full", "focus", "only", "implied")
COPY = "Copy the two values for the task named in the claim in table row order. Reply only with the two numbers separated by | (first row then second row)."


def original(cases):
    return [
        r
        for r in centered(cases)
        if r["mode"] in ("main", "mirror") and r["procedure"] == "direct"
    ]


def key(row, arm):
    if arm == "only":
        variant = {"win": "edit", "lose": "false"}.get(row["variant"], row["variant"])
        return f"{row['request_id'].split('-')[0]}-{row['mode']}-{variant}-single-only"
    return row["request_id"].removesuffix("direct") + arm


def requests(cases):
    result = {}
    for r in original(cases):
        caption, header, a, b, claim, question = r["prompt"].splitlines()
        label = header.split(" | ")[2]
        focus = f"Use only the {label} column. Ignore results in all other columns."
        table = [caption, header, a, b, claim]
        reduced = [" | ".join(line.split(" | ")[::2]) for line in [header, a, b]]
        prompts = {
            "full": r["prompt"],
            "focus": "\n".join([*table, focus, question]),
            "only": "\n".join([caption, *reduced, claim, question]),
            "implied": "\n".join([*table, COPY]),
        }
        for arm, prompt in prompts.items():
            rid = key(r, arm)
            row = {
                **r,
                "arm": arm,
                "request_id": rid,
                "procedure": "copy" if arm == "implied" else "direct",
                "prompt": prompt,
            }
            if arm == "only":
                row.update(
                    order="single", target=0, canonical=False, variant=rid.split("-")[2]
                )
            if result.setdefault(rid, row) != row:
                raise ValueError("Reuse would collapse different decisions")
    if len(result) != len(cases) * 54:
        raise ValueError("Wrong panel")
    return list(result.values())
