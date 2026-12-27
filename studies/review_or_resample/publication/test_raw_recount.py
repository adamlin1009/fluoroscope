"""Small invented banks. No study assets, tokenizers, releases or models."""

from copy import deepcopy
import gzip
from hashlib import sha256
from itertools import product
import json

import pytest

from . import raw_recount as audit

AUTHORS = ("qwen", "olmo")
READERS = ("llama", "gemma", "mistral", "phi")
AXES = ["risk", "value", *(f"axis{i}" for i in range(26))]


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode()


def stamp(obj):
    return sha256(encode(obj)).hexdigest()


def write(file, data):
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)
    return sha256(data).hexdigest()


def lines(file, rows):
    return write(file, b"".join(encode(r) + b"\n" for r in rows))


def response(prompt, seed, vote, *, draft=None, retry=False):
    writer = draft is not None

    def step(text, answer, first=False, forced=False):
        event = dict(
            text=text,
            answer=answer,
            seed=0 if forced else seed,
            sample=writer and first,
            input_hash=stamp(prompt),
            input_tokens=40,
            output_tokens=1 if forced else 3,
            cached=3,
            seconds=(1 + seed) / 2**32,
            eos=not forced,
        )
        if event["sample"]:
            event["logp"] = [-1.0, -3.0, -100.0]
        return event

    text = (draft or "My reason.") + "\nVERDICT " + ("YES" if vote else "NO")
    text = text if vote is not None else "Unsure."
    attempts = (
        [step("Unsure.", None, first=True), step(text, vote)]
        if retry
        else [step(text, vote, first=True)]
    )
    extra = []
    if vote is None and not writer:
        extra = [step("Y", None, forced=True), step("ES", None, forced=True)]
    return dict(
        attempts=attempts,
        extra=extra,
        vote=vote,
        second=1 if extra else vote,
        delivered=text if vote is not None else None,
        layout=None,
    )


def project(grid, recovered=False):
    if isinstance(grid, list):
        fields = [project(item, recovered) for item in grid]
        return [v for v, _ in fields], [k for _, k in fields]
    attempts = [] if grid is None else grid["attempts"] + (grid["extra"] if recovered else [])
    vote = None if grid is None else grid["second" if recovered else "vote"]
    return vote, dict(
        input=40 * len(attempts),
        output=sum(a["output_tokens"] for a in attempts),
        calls=len(attempts),
        cached=3 * len(attempts),
        seconds=sum(a["seconds"] for a in attempts),
        usd=0,
    )


def invented(tmp_path, fault=None):
    """Make every digest agree even when a semantic corruption is injected."""
    public = tmp_path / "studies/review_or_resample"
    private = tmp_path / "artifacts/reviewer/expansion/private"
    roster = [
        dict(
            id=k,
            task=f"Invented café {k}",
            group="G" if k != "D" else "H",
            corpus="stints" if k != "D" else "boolq",
            phi=k != "D",
        )
        for k in "BCDA"
    ]
    pop = private / "population"
    selection = dict(
        inputs=4,
        selected=lines(pop / "roster.jsonl", roster),
        routes=write(pop / "routes.json", encode({"G": dict(anchor="A", phi=True)})),
    )
    path = "studies/review_or_resample/manifests/selection.json"
    spec = dict(
        implementation="a" * 64,
        seed=730109,
        population=selection["selected"],
        files={path: write(tmp_path / path, encode(selection))},
    )
    write(public / "manifests/commitment.json", encode(spec))
    trace, raw = {}, {}
    for model in (*AUTHORS, *READERS):
        for part in ("evaluation", "probe") if model in AUTHORS else ("evaluation",):
            all_entries = []
            for case in roster:
                uid = case["id"]
                wire = stamp([730109, "wire", model, uid, 0])
                request = dict(id=wire, task=case["task"])
                calls = {}
                named = raw[part, model, uid] = {}
                if model in AUTHORS:
                    for i in range(6 if part == "evaluation" else 1):
                        name = f"w{i}" if part == "evaluation" else "perturbed"
                        seed = int(stamp([20261226, "draw", wire, i])[:8], 16)
                        invalid = (uid, model, i) == ("B", "qwen", 1)
                        calls[name] = named[i] = response(
                            request,
                            seed,
                            None if invalid else i % 2,
                            draft=f"Form {uid} {model} {i % 4}.",
                            retry=invalid or i == 2,
                        )
                else:
                    slots = list(product(AUTHORS, range(6)))
                    if model == "phi" and not case["phi"]:
                        slots.clear()
                    if model != "phi" and case["corpus"] == "stints":
                        slots.append(("anchor", 0))
                    slots.sort(key=lambda s: stamp([730109, "advice", model, uid, *s]))
                    advice = request["advice"] = []
                    for i, (w, draw) in enumerate([("blind", 0), *slots], start=-1):
                        role = (w, draw)
                        key = "blind" if i < 0 else f"a{i}"
                        seed = int(stamp([20261226, "reader", wire, model, key])[:8], 16)
                        text = None
                        if i >= 0:
                            author, src = ("qwen", "A") if w == "anchor" else (w, uid)
                            text = raw["evaluation", author, src][draw]["delivered"]
                            advice.append(text)
                            if text is None:
                                named[role] = None
                                continue
                        invalid = uid == "D" and (model, w, draw) in {
                            ("gemma", "olmo", 0),
                            ("phi", "blind", 0),
                        }
                        vote = (READERS.index(model) + draw + int(w == "olmo")) % 2
                        calls[key] = named[role] = response(
                            [case["task"], text], seed, None if invalid else vote, retry=invalid
                        )
                    if fault == "packet" and model == "llama" and uid == "D":
                        advice.reverse()
                order = sorted(calls, key=lambda k: stamp([20261226, "order", model, wire, k]))
                entry = dict(id=wire, order=order, calls=deepcopy(calls))
                if model == "qwen" and part == "evaluation" and uid == "A":
                    if fault == "seed":
                        entry["calls"]["w1"]["attempts"][0]["seed"] += 1
                    if fault == "answer":
                        entry["calls"]["w1"]["attempts"][0]["text"] = "Reason.\nVERDICT NO"
                    if fault == "identity":
                        entry["id"] = "unrelated"
                all_entries.append((request, entry))
            all_entries.sort(key=lambda pair: pair[0]["id"])
            packets, entries = zip(*all_entries, strict=True)
            root = private / part / spec["implementation"] / model
            job = dict(study=stamp(spec), part=part, model=model, input_hash=stamp(packets))
            blocks = []
            for j in range(2):
                ix = slice(2 * j, 2 * j + 2)
                body = dict(job=stamp(job), index=j, inputs=stamp(packets[ix]), entries=entries[ix])
                blob = gzip.compress(encode(dict(body=body, hash=stamp(body))))
                blocks.append(write(root / f"block-{j:03}.json.gz", blob))
            files = dict(
                job=write(root / "job.json", encode(job)),
                complete=write(root / "complete.json", encode(dict(complete=True, blocks=blocks))),
            )
            trace[f"{part}_{model}"] = dict(items=4, blocks=2, files=files)

    scores = dict(
        study=stamp(spec),
        axes=AXES,
        slots=["w0", "w1", "w2"],
        predictions={},
        writer_receipts={w: trace["evaluation_" + w]["files"] for w in AUTHORS},
    )
    decisions = []
    for w in AUTHORS:
        forecasts = []
        for case in roster:
            uid = case["id"]
            calls = raw["evaluation", w, uid]
            views = [raw["evaluation", m, uid] for m in READERS]
            solo = views[-1]
            valid = calls[1]["vote"] is not None
            score = dict(
                id=uid,
                confidence=-2.0 if valid else None,
                feature_s=0.25 if valid else 0.0,
                feature_wall_s=0.125 if valid else 0.0,
                pred={k: (i + ord(uid) + AUTHORS.index(w)) / 100 for i, k in enumerate(AXES)}
                if valid
                else None,
            )
            forecasts.append(deepcopy(score))
            row = dict(
                **score,
                writer=w,
                corpus=case["corpus"],
                group=case["group"],
                cost={},
                unique3=3 if valid else None,
                unique6=4 if valid else None,
            )
            grids = dict(
                drafts=list(calls.values()),
                perturbation=raw["probe", w, uid][0],
                reads=[[view[w, j] for j in range(6)] for view in views[:3]],
                blind=[view["blind", 0] for view in views[:3]],
                solo=solo["blind", 0],
                fourth=[solo[w, j] for j in range(6)] if case["phi"] else None,
            )
            for key, shape in grids.items():
                for recover in [False] if key in ("drafts", "perturbation") else [False, True]:
                    name = (
                        "recovered" if key == "reads" and recover else key + "_recovered" * recover
                    )
                    row[name], row["cost"][name] = (
                        (None, None) if shape is None else project(shape, recover)
                    )
            decisions.append(row)
        if w == "olmo":
            if fault == "confidence":
                forecasts[0]["confidence"] = -47.0
            if fault == "duplicate":
                forecasts[0] = forecasts[1]
            if fault == "axis":
                del forecasts[0]["pred"]["risk"]
        scores["predictions"][w] = dict(
            records=4,
            valid=sum(r["pred"] is not None for r in forecasts),
            sha256=lines(private / f"forecasts/{w}.jsonl", reversed(forecasts)),
        )
    row = decisions[0]
    if fault == "slots":
        row["cost"]["drafts"].reverse()
    if fault == "skipped":
        row["cost"]["reads"][0][1]["calls"] = 1
    if fault == "transfer":
        p = decisions[4]["pred"]
        p["risk"], p["value"] = p["value"], p["risk"]
    if fault == "reader":
        row["reads"][0], row["reads"][1] = row["reads"][1], row["reads"][0]
    if fault == "blind":
        row["blind"][0] ^= 1
    if fault == "fourth":
        row["fourth"][0] ^= 1
    if fault == "recovery":
        decisions[6]["recovered"][1][0] ^= 1
    if fault == "probe":
        row["perturbation"] ^= 1
    if fault == "solo":
        decisions[2]["solo"] = 1
    projection = dict(decisions=lines(private / "projection/decisions.jsonl", decisions))
    for name in ("blind", "blind_recovered", "frozen", "recovered"):
        text = "" if name.startswith("blind") else raw["evaluation", "qwen", "A"][0]["delivered"]
        table = [
            dict(id=k, advice_hash=sha256(text.encode()).hexdigest(), votes=[0, 1, 0])
            for k in "ABC"
        ]
        if fault == "anchor" and name == "frozen":
            table[1]["votes"][0] ^= 1
        projection[name] = lines(private / f"projection/{name}.jsonl", table)
    seal = dict(
        study=stamp(spec),
        forecasts=write(public / "predictions/forecasts.json", encode(scores)),
        trace=trace,
        projection=projection,
    )
    write(public / "predictions/joint.json", encode(seal))
    for row in decisions:
        row["label"] = 0
        if row["corpus"] == "stints":
            row["family"] = "made up"
    if fault == "projection":
        decisions[1]["additional"] = True
    release = dict(
        study=stamp(spec),
        predictions=stamp(seal),
        items=4,
        writer_inputs=8,
        files=dict(decisions=lines(private / "joined/decisions.jsonl", decisions)),
    )
    write(private / "joined/release.json", encode(release))
    reports = dict(
        panel=write(public / "results/panel.json.xz", b"invented"),
        routing=write(public.parent / "review_value/results/routing.json.xz", b"invented"),
    )
    write(public / "results/manifest.json", encode(dict(join=release, reports=reports)))
    return public, private


def test_complete(tmp_path, capsys):
    counts = audit.audit(*invented(tmp_path))
    assert counts == dict(
        items=4,
        jobs=8,
        blocks=16,
        writer_rows=8,
        writer_slots=48,
        missing_drafts=1,
        invalid_starts=1,
        forecasted_starts=7,
        risk_and_value_scores=14,
        perturbations=8,
        unaided_calls=16,
        advised_calls=185,
        skipped_advice=4,
        reader_deferrals=2,
        control_rows=12,
    )
    assert capsys.readouterr() == ("", "")


@pytest.mark.parametrize(
    ("fault", "message"),
    [
        ("seed", "Attempt identity"),
        ("answer", "Attempt verdict"),
        ("identity", "Request order"),
        ("packet", "Input packet"),
        ("confidence", "First-three confidence"),
        ("axis", "Named forecast"),
        ("duplicate", "Forecast roster"),
        ("transfer", "Forecast transfer"),
        ("slots", "Writer slots"),
        ("probe", "Writer slots"),
        ("anchor", "Control advice"),
        ("projection", "Projection receipt"),
        *(
            (key, "Reader slots")
            for key in ("reader", "fourth", "blind", "solo", "skipped", "recovery")
        ),
    ],
)
def test_rejects_resealed_mistakes(tmp_path, fault, message):
    with pytest.raises(audit.Mismatch, match=message):
        audit.audit(*invented(tmp_path, fault))


def test_requires_scored_release(tmp_path):
    public, private = invented(tmp_path)
    write(public / "results/panel.json.xz", b"unrelated")
    with pytest.raises(audit.Mismatch, match="Report"):
        audit.audit(public, private)
    (public / "results/manifest.json").unlink()
    with pytest.raises(audit.Mismatch, match="Missing or malformed scored inputs"):
        audit.audit(public, private)


@pytest.mark.parametrize(
    ("text", "method"),
    [
        ("VERDICT YES\nProof.", "opening_line"),
        ("Part\nVERDICT YES\nTwo", "standalone"),
        ("VERDICT YES (Proof.)", "parenthetical"),
        ("VERDICT YES: Proof.", "opening_punctuation"),
        ("Proof. (VERDICT YES)", "parenthesis_at_end"),
        ("Proof. VERDICT YES", "newline"),
    ],
)
def test_layout(text, method):
    call = response("invented", 42, 1, draft="Proof.")
    call["attempts"][0].update(text=text, answer=None)
    reason = {"standalone": "Part\nTwo", "parenthetical": "(Proof.)"}.get(method, "Proof.")
    call.update(layout=method, delivered=reason + "\nVERDICT YES")
    assert audit._chain(call, 42, True)[0] == call["delivered"]


def test_invalid_writer_and_ambiguous_repair():
    for text in (
        "VERDICT YES",
        "Proof.\nVERDICT YES\nNo decision.",
        "a" * 390 + "\nVERDICT YES",
        "<|user|>\nVERDICT YES",
        "123\nVERDICT NO",
        "Bad\ufffd\nVERDICT NO",
    ):
        assert audit._parse(text, True) is None
    assert audit._parse("VERDICT YES", False) == 1
    assert audit._layout("A. VERDICT YES\nB. VERDICT NO", True) is None
