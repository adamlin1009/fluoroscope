"""Stage weights only. No data bank or key path reaches the cache app."""

import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

import modal

import budget
import cache_jobs
from study import BASE, MODELS, WORK, models, must
from common import json_read, put


@contextmanager
def charged_app(app, token):
    from contextlib import ExitStack

    with ExitStack() as stages:
        with budget.provision("build", token, 2400) as (r, meta):
            stages.enter_context(modal.enable_output())
            stages.enter_context(app.run())
            meta["app"] = app.app_id
            put(budget.LEDGER / (r["id"] + ".app.json"), meta)
        yield app


def prepare(model):
    spec = models()[model]
    output = WORK / "private" / "cache" / (model + ".json")
    if output.is_file():
        must(json_read(output)["revision"] == spec["revision"], "Receipt changed")
        return
    tok = {key: (BASE / "models" / model / key).read_bytes() for key in spec["tokenizer"]}
    must(
        all(hashlib.sha256(data).hexdigest() == spec["tokenizer"][k] for k, data in tok.items()),
        "Unverified tokenizer",
    )
    with budget.provision("prepare", "stage-" + model, 1450) as (r, meta):
        meta.update(app=cache_jobs.app.app_id, model=model)
        receipt = cache_jobs.stage.remote(model, spec, tok, r["cutoff"])
        must(receipt["revision"] == spec["revision"], "Checkpoint changed")
        put(output, receipt)
        print(
            "Verified", model, receipt["bytes"], "in", round(receipt["seconds"], 1), "s", flush=True
        )


def main(names):
    todo = [k for k in names if not (WORK / "private" / "cache" / (k + ".json")).exists()]
    if todo:
        with charged_app(cache_jobs.app, "prepare-" + ("-".join(todo))):
            with ThreadPoolExecutor(max_workers=2) as thread:
                list(thread.map(prepare, todo))
    budget.report()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", nargs="*", choices=MODELS)
    main(parser.parse_args().model or MODELS)
