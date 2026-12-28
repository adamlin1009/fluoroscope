"""Simulator side. Loads only existing banks. Never pass a Bank into a policy."""

import ast
import csv
import hashlib
import re
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from .feedback import NEW, OLD, Feedback, release
from .fetch import BLOBS, fetch

DEV = ("strategyqa", "mmlu")
OUT = ("gsm8k", "svamp", "gqa", "jigsaw")
ROLES = {
    "development": (
        "gemma3_12b",
        "qwen3_32b",
        "gpt35_turbo",
        "gemini25_flash",
        "claude35_haiku",
        "gpt_4o",
    ),
    "turnover": (
        "claude37_sonnet",
        "gpt5",
        "gemini25_pro",
        "claude45_sonnet",
        "gemini3_pro",
        "gpt5_2",
    ),
    "composition": (
        "gemma3_27b",
        "gpt5_1",
        "claude37_sonnet",
        "claude45_opus",
        "gemini3_flash",
        "gpt5_2",
    ),
}
NUM = re.compile(
    r"^[+-]?(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d*)?|\.\d+)(?:e[+-]?\d{1,3})?$", re.ASCII
)


def normal(s):
    return " ".join(s.casefold().split())


def parse(task, raw, *, truth=False, threshold=0.5, strict=False):
    """Canonical strings or nonnegative integer codes. Never turn abstention into NO."""
    x = normal(raw)
    if task == "strategyqa" and truth:
        v = {"false": 0, "true": 1}.get(x)
    elif task == "jigsaw" and truth:
        t = float(x)
        if not 0 <= t <= 1:
            raise ValueError("toxicity scale")
        v = int(t > threshold if strict else t >= threshold)
    elif task in ("jigsaw", "strategyqa"):
        v = {"yes": 1, "no": 0}.get(x)
    elif task == "mmlu":
        v = {c: i for i, c in enumerate("0123" if truth else "abcd")}.get(x)
    elif task in ("svamp", "gsm8k"):
        if task == "gsm8k" and truth:
            if "####" not in x:
                raise ValueError("missing answer delimiter")
            x = x.rsplit("####", 1)[1].strip()
        v = Decimal(x.replace(",", "")) if NUM.fullmatch(x) else None
    elif task == "gqa":
        v = x or None
    else:
        raise KeyError(task)
    if truth and v is None:
        raise ValueError(f"missing or invalid {task} reference")
    return v


def key(task, raw):
    """Question and grouping keys never use a vote or label."""
    if task in ("gqa", "mmlu"):
        # MMLU embeds an array expression and an answer field. Never execute it.
        tree = ast.parse(raw.strip(), mode="eval").body
        if not isinstance(tree, ast.Dict):
            raise ValueError("expected question mapping")
        d = {
            k.value: v.value
            for k, v in zip(tree.keys, tree.values, strict=True)
            if isinstance(k, ast.Constant)
            and k.value in {"question", "image_id"}
            and isinstance(v, ast.Constant)
        }
        question = normal(d["question"])
        if task == "gqa":
            return question + "|" + str(d["image_id"]), str(d["image_id"])
        return question, question
    question = normal(raw)
    if task == "svamp":
        # Separate the final interrogative, then mask names and numbers.
        story = re.sub(r"(?:^|(?<=[.!?])\s+)[^.!?]*\?\s*$", "", raw).strip() or raw
        story = re.sub(r"\b[A-Z][a-z]+\b", "@", story)
        story = re.sub(r"\d+(?:[.,]\d+)*", "#", story)
        return question, normal(story)
    return question, question


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def source_index(task):
    if task not in BLOBS:
        raise ValueError("unknown source")
    csv.field_size_limit(64_000_000)
    with fetch(task).open(encoding="utf-8-sig", newline="") as f:
        keys = [key(task, row["question"]) for row in csv.DictReader(f)]
    return [digest(q) for q, _ in keys], np.unique(
        [g for _, g in keys], return_inverse=True
    )[1]


@dataclass(frozen=True)
class Bank:
    task: str
    roster: str
    votes: np.ndarray
    truth: np.ndarray
    group: np.ndarray
    classes: int

    def __post_init__(self):
        n = len(self.truth)
        if (
            self.votes.ndim != 2
            or n != len(self.votes)
            or self.truth.shape != (n,)
            or self.group.shape != (n,)
        ):
            raise ValueError("invalid bank")
        if any(a.dtype.kind not in "iu" for a in (self.votes, self.truth, self.group)):
            raise ValueError("integer arrays required")
        if (
            np.any(self.votes < -1)
            or np.any(self.truth < 0)
            or max(self.votes.max(), self.truth.max()) >= self.classes
        ):
            raise ValueError("invalid class")
        if not np.array_equal(np.unique(self.group), np.arange(self.g)):
            raise ValueError("noncompact groups")

    @property
    def n(self):
        return len(self.truth)

    @property
    def g(self):
        return int(self.group.max()) + 1

    @property
    def shared_new(self):
        return (0, 1, 3) if self.roster == "archive" else (1, 3, 4)

    def scaled(self, a):
        """Cluster totals scaled so mean over clusters is the per-arrival mean."""
        x = np.asarray(a)
        if x.shape[0] != self.n:
            raise ValueError("missing cases")
        v = np.zeros((self.g, *x.shape[1:]))
        np.add.at(v, self.group, x)
        return v * (self.g / self.n)

    def emit(self, roles, rows=slice(None)):
        v = self.votes[rows][:, roles]
        y = np.full(len(v), -1, dtype=np.int64)
        mask = release(v) < 0
        # The only ordinary label access. No reference on any automatic row.
        y[mask] = self.truth[np.arange(self.n)[rows][mask]]
        return Feedback(roles, v.copy(), y)

    def actions(self, roles):
        return release(self.votes[:, roles])

    def wrong(self, roles):
        a = self.actions(roles)
        return (a >= 0) & (a != self.truth)

    def change(self, new=NEW):
        return self.wrong(new).astype(float) - self.wrong(OLD)


def public(task, roster, **kw):
    if (task in DEV) != (roster == "development") or task not in DEV + OUT:
        raise ValueError("development/turnover crossover")
    _, groups = source_index(task)
    models = ROLES[roster]
    v, y = [], []
    book = {}

    def code(a):
        if a is None:
            return -1
        if isinstance(a, int):
            return a
        return book.setdefault(a, len(book))

    with fetch(task).open(encoding="utf-8-sig", newline="") as f:
        raw_y = []
        for i, r in enumerate(csv.DictReader(f)):
            if int(r["index"]) != i:
                raise ValueError("index discontinuity")
            v.append([code(parse(task, r["prediction_" + m])) for m in models])
            raw_y.append(r["ground_truth"])
    # Votes have a complete codebook before any reference is decoded.
    y = [code(parse(task, t, truth=True, **kw)) for t in raw_y]
    return Bank(
        task,
        roster,
        np.asarray(v),
        np.asarray(y),
        groups,
        4 if task == "mmlu" else max(2, len(book)),
    )


def archive():
    """Only unaided raw votes. The fourth draft-conditioned reader is ineligible."""
    from studies.draft_visibility.archive import BANK, load, records
    from studies.review_or_resample.analysis import PUBLIC, READERS

    if tuple(READERS) != ("llama", "gemma", "mistral"):
        raise ValueError("reader order")
    a = load()
    rows = {
        r["id"]: r
        for r in records(BANK / "joined/decisions.jsonl")
        if r["writer"] == "qwen" and r["corpus"] in PUBLIC
    }
    for task in PUBLIC:
        ids = a.ids[task]

        def val(i):
            r = rows[i]
            return [-1 if x is None else int(x) for x in [*r["blind"], r["solo"]]]

        votes = np.array([val(i) for i in ids])
        ys = np.array([a.truth[i] for i in ids], dtype=int)
        # The read-only X1 decoder independently checks both writers and all IDs.
        w = a.tables[task].writers["qwen"]
        if not np.array_equal(
            np.column_stack((w.blind, w.solo)),
            np.where(votes < 0, -1, votes == ys[:, None]),
        ):
            raise ValueError("unaided crosswalk mismatch")
        groups = np.unique(
            [a.clusters[a.roster[i]["group"]] for i in ids], return_inverse=True
        )[1]
        yield Bank(task, "archive", votes, ys, groups, 2)
