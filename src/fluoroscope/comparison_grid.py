"""Run the original reviewer grid on an already authorized, frozen Study."""

import json
import math
import re
import sys
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path
from statistics import mean
from tempfile import mkdtemp

import torch

from .reviewer.analysis import analyze, load_cache
from .reviewer.data import TRAINING, VOICES, eval_rows, read_rows, training_rows
from .reviewer.model import encode
from .reviewer.run import BASE, STAGES, Study, digest, write_json
from .reviewer.stats import summarize, verdicts


def _check_plan(study, include_test):
    if (
        study.pilot
        or study.variants != VOICES
        or study.plan["seeds"] != [11, 22, 33]
        or study.plan["steps"] != {"early": 5, "middle": 25, "final": 50}
        or digest(study.root / "plan.json") != study.id
    ):
        raise ValueError("Expected the frozen three-seed reviewer study")
    for name, expected in study.plan["data_sha256"].items():
        if (include_test or not name.startswith("test_")) and digest(
            study.root / "data" / name
        ) != expected:
            raise ValueError(f"Changed data export: {name}")


def _preserve(root, path):
    """Set interrupted writes aside before the reviewer restarts that unit."""
    if path.exists():
        archive = root / "interrupted"
        archive.mkdir(exist_ok=True)
        dest = Path(mkdtemp(dir=archive)) / path.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        path.rename(dest)


def _finite(x):
    return type(x) in (int, float) and math.isfinite(x)


def _fits(study, tok, *, resume=False):
    starts = {}
    for arm in TRAINING:
        token_hash = encode(tok, training_rows(study.data["train"], arm)).digest
        for state in study.states[1:]:
            if state.arm != arm:
                continue
            folder = state.folder(study.root).parent
            if resume and not (folder / "training.json").exists():
                _preserve(study.root, folder)
                continue
            meta = study.training(state)  # Rehash each stage, including 5 and 25.
            if (
                meta["inputs_sha256"] != token_hash
                or not re.fullmatch("[0-9a-f]{64}", meta["initial_sha256"])
                or set(meta["adapters"]) != set(STAGES)
                or len(meta["losses"]) != study.plan["steps"]["final"]
                or not all(map(_finite, meta["losses"]))
            ):
                raise ValueError(f"Invalid training record at {folder}")
            initial = meta["initial_sha256"]
            if starts.setdefault(state.seed, initial) != initial:
                raise ValueError("Different initializations within a seed")
    if len(set(starts.values())) != len(starts):
        raise ValueError("Repeated initialization across seeds")


def _scores(study, stage, tok, *, resume=False):
    split = "dev" if stage == "baseline" else stage
    cases = study.data[split]
    states = [BASE] if stage == "baseline" else study.states
    voices = ("author",) if stage == "baseline" else VOICES
    # This grid uses the pinned Qwen3-8B logit width, or the local CPU fixture.
    width = 151936 if study.plan["data_seed"] == 1701 else len(tok)
    done = 0
    for voice in voices:
        rows, lookup = eval_rows(cases, voice)
        tokens = encode(tok, rows)
        token_hash = tokens.digest
        ids = [r["request_id"] for r in rows]
        allowed = {answer[0] for answer in tokens.answers.values()}
        for state in states:
            path = state.results(study.root, split, voice)
            if resume and not (path / "summary.json").exists():
                _preserve(study.root, path)
                continue
            info = study.result(state, split, voice)
            records = read_rows(path / "predictions.jsonl")
            if (
                info["inputs_sha256"] != token_hash
                or info["answer_ids"] != tokens.answers
                or [r["request_id"] for r in records] != ids
            ):
                raise ValueError(f"Wrong token IDs or request order at {path}")
            for r in records:
                yes, no = r["logp_yes"], r["logp_no"]
                if (
                    not (_finite(yes) and _finite(no))
                    or max(yes, no) > 0
                    or r["verdict"] != ("YES" if yes > no else "NO")
                    or type(r["top_token"]) is not int
                    or not 0 <= r["top_token"] < width
                    or (yes < no and r["top_token"] == tokens.answers["YES"][0])
                    or (no < yes and r["top_token"] == tokens.answers["NO"][0])
                ):
                    raise ValueError(f"Invalid score or verdict at {path}")
            metrics = summarize(cases, verdicts(cases, voice, records))
            metrics.update(
                ties=sum(r["logp_yes"] == r["logp_no"] for r in records),
                top_other_rate=mean(r["top_token"] not in allowed for r in records),
            )
            if metrics != info["metrics"]:
                raise ValueError(f"Wrong summary metrics at {path}")
            if split == "dev" and voice == "author":
                keys, inputs, acts = load_cache(study, state, voice)
                selected = [
                    i for i, key in enumerate(ids) if lookup[key][1] != "neutral"
                ]
                if (
                    keys != [ids[i] for i in selected]
                    or inputs != [tokens.prompts[i] for i in selected]
                    or acts.ndim != 3
                    or len(acts) != len(selected)
                    or not torch.isfinite(acts).all()
                ):
                    raise ValueError(f"Invalid activation cache at {path}")
            done += 1
    return done


def _receipt(study, stage):
    return study.root / "analysis" / stage / "complete.json"


FIGURE_NAMES = {
    "baseline": ("baseline",),
    "dev": ("author_dev", "effects_dev", "internals_dev"),
    "test": ("author_test", "effects_test"),
}


def figure_hashes(figures, stage):
    return {
        f"{stage}/{name}.{ext}": digest(figures / stage / f"{name}.{ext}")
        for name, ext in product(FIGURE_NAMES[stage], ("pdf", "png"))
    }


def _manifest(study, stage, figures):
    """Bind reports to raw summaries, which in turn bind predictions and weights."""
    folder = _receipt(study, stage).parent
    names = ["metrics.csv", "tables.csv", "study.json"]
    if stage != "test":
        names.append("probes.csv")
    if stage == "dev":
        names.append("diffs.csv")
    paths = [folder / name for name in names]
    if stage == "baseline":
        paths.append(BASE.results(study.root, "dev", "author") / "summary.json")
    else:
        paths.extend(
            [
                folder / "effects.csv",
                _receipt(study, "baseline" if stage == "dev" else "dev"),
            ]
        )
        paths.extend(
            state.folder(study.root).parent / "training.json"
            for state in study.states
            if state.stage == "final"
        )
        paths.extend(
            state.results(study.root, stage, voice) / "summary.json"
            for state, voice in product(study.states, VOICES)
        )
    return {
        "plan": study.id,
        "figure_sha256": figure_hashes(figures, stage),
        "sha256": {str(p.relative_to(study.root)): digest(p) for p in paths},
    }


def _verify_stage(study, stage, tok, figures):
    if stage == "dev":
        _fits(study, tok)
    _scores(study, stage, tok)
    if json.loads(_receipt(study, stage).read_text()) != _manifest(
        study, stage, figures
    ):
        raise ValueError(f"Changed {stage} analysis or raw records")


def verify_grid(study: Study, split: str, figures: Path):
    """Verify a sealed grid and all preceding stages without loading model weights."""
    if split not in ("dev", "test"):
        raise ValueError("Expected dev or test")
    _check_plan(study, split == "test")
    tok = study.tokenizer()
    for stage in ("baseline", "dev", "test"):
        _verify_stage(study, stage, tok, figures)
        if stage == split:
            return


class _Progress:
    """Expose only counts to HQ while Study prints per-cell test metrics."""

    def __init__(self, done, total):
        self.out, self.done, self.total = sys.stdout, done, total

    def write(self, text):
        if text.startswith("Scoring "):
            print(
                f"HQ_PROGRESS {self.done}/{self.total} Scoring test",
                file=self.out,
                flush=True,
            )
            self.done += 1
        return len(text)

    def flush(self):
        self.out.flush()


def run_grid(
    study: Study, figures: Path, *, include_test: bool = False, before_test=None
):
    """Resume complete fits and cells. Always finish development before test."""
    if type(include_test) is not bool:
        raise TypeError("include_test must be a boolean")
    _check_plan(study, False)
    if _receipt(study, "dev").exists() and not _receipt(study, "baseline").exists():
        raise ValueError("Missing baseline receipt for completed development")
    if (
        include_test
        and not _receipt(study, "dev").exists()
        and any(
            state.results(study.root, "test", voice).exists()
            for state, voice in product(study.states, VOICES)
        )
    ):
        raise ValueError("Missing development receipt for test resume")
    tok = study.tokenizer()
    stages = ("baseline", "dev", "test") if include_test else ("baseline", "dev")
    for stage in stages:
        if stage == "test":
            # Re-read the new receipts and check the approved environment at the boundary.
            verify_grid(study, "dev", figures)
            if before_test is not None:
                before_test()
            _check_plan(study, True)
        receipt = _receipt(study, stage)
        if receipt.exists():
            _verify_stage(study, stage, tok, figures)
            continue
        baseline = stage == "baseline"
        split = "dev" if baseline else stage
        if stage == "dev":
            _fits(study, tok, resume=True)
        done = _scores(study, stage, tok, resume=True)
        if stage == "dev":
            study.train()
            _fits(study, tok)
        if stage == "test":
            total = len(study.states) * len(VOICES)
            with redirect_stdout(_Progress(done, total)):
                study.evaluate("test")
            print(f"HQ_PROGRESS {total}/{total} Scored test", flush=True)
        else:
            study.evaluate("dev", baseline=baseline)
        _scores(study, stage, tok)
        _preserve(study.root, receipt.parent)
        _preserve(figures, figures / stage)
        analyze(study, split, figures, baseline=baseline)
        write_json(receipt, _manifest(study, stage, figures))
