"""Stage the two additional public snapshots. Never transfer login tokens."""

from concurrent.futures import ThreadPoolExecutor
from binding import WORK, EXTRA, path_for, models, must, sha
from common import json_read, put

import ledger
import cache_expansion as cloud


def stage(name):
    save = WORK / "private/assets" / (name + ".json")
    spec = models()[name]
    if save.exists():
        must(json_read(save)["revision"] == spec["revision"], "Asset drift")
        return
    assets = {f: (path_for(name) / f).read_bytes() for f in spec["tokenizer"]}
    must({f: sha(b) for f, b in assets.items()} == spec["tokenizer"], "Wrong asset")
    with ledger.reserve("prepare", "assets-" + name, 1450, cloud.app.app_id) as (r, metadata):
        answer = cloud.stage.remote(name, spec, assets, r["cutoff"])
        must(answer["revision"] == spec["revision"], "Received wrong revision")
        metadata.update(answer)
        put(save, answer)
        print(name, answer["bytes"], "verified bytes")


if __name__ == "__main__":
    ledger.snapshot()
    todo = [m for m in EXTRA if not (WORK / f"private/assets/{m}.json").exists()]
    if todo:
        with ledger.application(cloud.app, "stage-models"):
            with ThreadPoolExecutor(max_workers=2) as pool:
                list(pool.map(stage, todo))
    ledger.snapshot()
