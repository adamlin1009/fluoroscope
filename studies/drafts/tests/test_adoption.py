"""The documented decision rule must actually control the deployed request."""

import hashlib
from zipfile import ZipFile

from common import HERE, digest, json_read
from format_trial import ORIGINAL, TEMPLATE
from prompts import FORMAT, content, size


def test_trial_is_binding_and_unmodified():
    prior = json_read(HERE / "frozen/format-trial.json")
    for name, h in prior["files"].items():
        if name == "prompts.py":
            with ZipFile(HERE / "frozen/v1.code.zip") as z:
                assert hashlib.sha256(z.read(name)).hexdigest() == h
        else:
            assert digest(HERE / name) == h
    assert prior["template"] == TEMPLATE and prior["original"] == ORIGINAL
    data = json_read(HERE / "format_trial.json")
    counters = data["observations"]
    a = counters["mistral"]["original"]
    b = counters["mistral"]["template"]
    assert b["requests"] == a["requests"] == 72
    good = (
        b["strict"] >= a["strict"] + 8 and b["retry"] <= a["retry"] and b["invalid"] <= a["invalid"]
    )
    good = good and sum(counters[m]["template"]["invalid"] for m in ("qwen", "llama", "gemma")) == 0
    assert good == data["adopt_template"]
    assert FORMAT == (TEMPLATE if good else ORIGINAL)
    assert size(FORMAT) <= size(ORIGINAL)
    for writer in (False, True):
        assert content("example", writer=writer).endswith(FORMAT)
