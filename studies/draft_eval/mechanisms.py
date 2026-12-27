"""Mechanism accounting on complete matched panels and hypothetical advice patterns."""

from itertools import product
from collections import Counter
import numpy as np

from study import must
from common import READERS
from reference import fluoroscope_drafts as ref
from projection import CATEGORIES
from allocation import EPS, weights, interval, ratio

P_GRID = (0.0, 0.10, 0.25, 0.40, 0.50, 0.75, 1.0)
PATTERNS = np.array(list(product((0, 1), repeat=3)))
CLOSE = dict(atol=1e-11, rtol=1e-11)


def matched(effect, mask=None):
    a = np.asarray(effect, float)
    a = a if mask is None else a[mask]
    if len(a) < 2:
        return dict(
            n=len(a), gain_pp=100 * float(a[0]) if len(a) else None, paired_percentiles_pp=None
        )
    return ref.paired_summary(a)


def drivers(x, y, effect):
    """Retain stable identities and signs jointly, plus switch counts by reader."""
    moving = x.max(axis=2) != x.min(axis=2)
    count = moving.sum(axis=1)
    keys = []
    for i, k in enumerate(count):
        if k != 2:
            keys.append(("zero", "one", None, "three")[k])
        else:
            fixed = int(np.flatnonzero(~moving[i])[0])
            a, b = x[i, moving[i], :]
            cov_code = int(len(a) * (a @ b) - a.sum() * b.sum())
            direction = "aligned" if cov_code > 0 else "opposed" if cov_code < 0 else "uncorrelated"
            status = "right" if x[i, fixed, 0] == y[i] else "wrong"
            keys.append(f"two/{direction}/{READERS[fixed]}/{status}")
    portions = {}
    for name in sorted(set(keys)):
        mask = np.array(keys) == name
        v = effect[mask]
        portions[name] = dict(
            n=len(v),
            contribution_pp=float(v.sum() * 100 / len(effect)),
            helped=int((v > EPS).sum()),
            hurt=int((v < -EPS).sum()),
        )
    np.testing.assert_allclose(effect[count <= 1], 0, **CLOSE)
    np.testing.assert_allclose(
        sum(p["contribution_pp"] for p in portions.values()), effect.mean() * 100, **CLOSE
    )
    return dict(
        n=len(effect),
        varying_by_reader=dict(zip(READERS, moving.sum(0).tolist(), strict=True)),
        varying=np.bincount(count, minlength=4).tolist(),
        groups=portions,
    )


def natural(data, meta, complete, arrays):
    x = data["votes"][complete]
    y = data["label"][complete]
    drafts = data["drafts"][complete]
    writer = arrays["writer"][complete, 0]
    copy = arrays["copy"][complete, 0]
    shared = arrays["shared"][complete, 0]
    review = arrays["distributed"][complete, 0]
    delta = review - shared
    # The same 3 marginal slot probabilities hold for every reader on every item.
    each = (x == y[:, None, None]).mean(2)
    for assignments in (ref.SHARED, ref.PERMS, ref.IID):
        np.testing.assert_allclose(
            (ref.cells(x, assignments) == y[:, None, None]).mean(axis=1), each, **CLOSE
        )
    movement = np.rint(6 * delta).astype(int)
    must(abs(movement).max() <= 2, "Natural upper bound")
    np.testing.assert_allclose(movement / 6, delta, **CLOSE)
    by_category = {}
    switches = x.min(2) != x.max(2)
    full_meta = [m for m, ok in zip(meta, complete, strict=True) if ok]
    for tag in CATEGORIES[:3]:
        mask = np.array([m["category"] == tag for m in full_meta])
        by_category[tag] = dict(
            n=int(mask.sum()),
            sensitive=int((movement[mask] != 0).sum()),
            varying_by_reader=switches[mask].sum(0).tolist(),
            at_least_two=int((switches[mask].sum(1) >= 2).sum()),
            different=int(np.count_nonzero(x[mask] != drafts[mask, None, :])),
            contrast=matched(delta, mask),
            review_minus_writer=matched(review - writer, mask),
        )
    # Estimate effects of disagreement with the recommendation, not the reason for disagreement.
    differing = x != drafts[:, None, :]
    fixes = differing & (x == y[:, None, None])
    spoils = differing & ~fixes
    residual = delta - (writer - copy)
    masks = {
        "no_retry": np.array([not m["natural_retries"] for m in full_meta]),
        "untouched": np.array(
            [not (m["natural_retries"] or m["natural_layouts"]) for m in full_meta]
        ),
    }
    movement_review = {}
    for i, base in (
        ("all", np.ones(len(y), bool)),
        ("disputed", drafts.min(1) != drafts.max(1)),
        ("unanimous", drafts.min(1) == drafts.max(1)),
    ):
        for tag, condition in (("sensitive", movement != 0), ("insensitive", movement == 0)):
            sel = base & condition
            movement_review[i + "/" + tag] = dict(
                review_minus_writer=matched(review - writer, sel),
                gains=float(((1 - writer) * review)[sel].sum()),
                harms=float((writer * (1 - review))[sel].sum()),
            )
    return dict(
        review_and_movement=movement_review,
        n=len(y),
        correct_individuals=each.mean(0).tolist(),
        histogram={str(k): int(np.sum(movement == k)) for k in range(-2, 3)},
        by_category=by_category,
        mechanism=drivers(x, y, delta),
        active_repairs={k: matched(delta, v) for k, v in masks.items()},
        complete_with_retry=int(sum(not v for v in masks["no_retry"])),
        complete_with_layout=sum(bool(m["natural_layouts"]) for m in full_meta),
        complete_with_conflicts=sum(bool(m["conflicts"]) for m in full_meta),
        any_duplicate=sum(m["unique"] < 3 for m in full_meta),
        changed_by_reader=differing.sum((0, 2)).tolist(),
        fixes_by_reader=fixes.sum((0, 2)).tolist(),
        spoils_by_reader=spoils.sum((0, 2)).tolist(),
        contradict_assigned=float(differing.mean()),
        corrected_versus_majority=float(((1 - writer) * review).mean()),
        spoiled_versus_majority=float((writer * (1 - review)).mean()),
        changed_majority=matched(review - writer),
        shared_minus_copy=matched(shared - copy),
        writer_minus_copy=matched(writer - copy),
        routing_minus_copy=matched(residual),
        six_unit_change_copy_histogram=dict(
            Counter(map(str, np.rint(6 * (writer - copy)).astype(int).tolist()))
        ),
        shared_copy_and_review_joint={
            f"{u},{v}": int(np.sum((movement == u) & (np.rint(6 * (writer - copy)) == v)))
            for u in range(-2, 3)
            for v in (-2, 0, 2)
        },
    )


def advice(data, groups):
    """Simulate recommendation errors, not independent reader errors. Do not drop failed patterns."""
    y = data["label"]
    x = data["signals"]
    ok = (x >= 0).all((1, 2))
    rows = np.arange(len(y))[:, None, None]
    selected = x[rows, ref.INDEX, y[:, None, None] ^ PATTERNS[None, :, :]]
    valid = (selected >= 0).all(2)
    correct = valid & ((selected == y[:, None, None]).sum(2) >= 2)
    blind = data["blind"]
    pair = ok & (blind >= 0).all(1)
    blind_ok = ((blind == y[:, None]).sum(1) >= 2).astype(float)
    k = PATTERNS.sum(1)
    w, _ = weights(groups)
    out = dict(complete=int(ok.sum()), matched_to_blind=int(pair.sum()), curve=[], patterns=[])
    for index, pat in enumerate(PATTERNS):
        out["patterns"].append(
            dict(
                pattern="".join(map(str, pat.tolist())),
                correct=int(correct[:, index].sum()),
                defer=int((~valid[:, index]).sum()),
                correct_on_complete=int(correct[ok, index].sum()),
            )
        )
    if ok.any():
        out["types"] = {
            r: dict(Counter(str(a) + str(b) for a, b in x[ok, i, :])) for i, r in enumerate(READERS)
        }
    for p in P_GRID:
        pmf = (p**k) * (1 - p) ** (3 - k)
        baseline = np.zeros(8)
        baseline[0] = 1 - p
        baseline[7] = p
        info = dict(p=p)
        for name, weights_ in (("shared", baseline), ("independent", pmf)):
            c = correct @ weights_
            d = (~valid) @ weights_
            info[name] = dict(
                correct=interval(w @ c),
                defer=interval(w @ d),
                incorrect=interval(w @ (1 - d - c)),
                conditional=interval(ratio(w @ c, 1 - w @ d)),
                complete_accuracy=float(c[ok].mean()) if ok.any() else None,
                minus_blind=matched(c - blind_ok, pair),
            )
        diff = correct @ (pmf - baseline)
        info["complete_gain"] = matched(diff, ok)
        info["operational_gain"] = interval(w @ diff)
        if ok.any():
            a, b = ref.stress(x[ok], y[ok], p)
            np.testing.assert_allclose(diff[ok], b - a, **CLOSE)
            if p == 0.25:
                out["drivers"] = drivers(x[ok], y[ok], diff[ok])
                sig = x[ok]
                follows = ((sig[:, :, 0] == 0) & (sig[:, :, 1] == 1)).sum(1)
                reverses = ((sig[:, :, 0] == 1) & (sig[:, :, 1] == 0)).sum(1)
                out["by_direction"] = {}
                for n_f in range(4):
                    for n_r in range(4 - n_f):
                        sel = (follows == n_f) & (reverses == n_r)
                        out["by_direction"][f"{n_f}F{n_r}R"] = dict(
                            matched=matched(diff[ok], sel),
                            contribution_pp=float(100 * diff[ok][sel].sum() / ok.sum()),
                        )
                # Independent minus shared by pattern including cancellation at the ends.
                for j, record in enumerate(out["patterns"]):
                    record.update(
                        independent_weight=float(pmf[j]),
                        shared_weight=float(baseline[j]),
                        contribution_pp=float(100 * (pmf[j] - baseline[j]) * correct[ok, j].mean()),
                    )
        out["curve"].append(info)
    return out


def decomposition(tab, boolq):
    """Symmetric composition and within-category terms in TabFact minus BoolQ."""
    result = {}
    for field in ("sensitive", "at_least_two"):
        comp = within = unmatched = 0.0
        for key in CATEGORIES[:3]:
            a, b = tab["by_category"][key], boolq["by_category"][key]
            if not a["n"] or not b["n"]:
                unmatched += a[field] / tab["n"] - b[field] / boolq["n"]
                continue
            ra, rb = a[field] / a["n"], b[field] / b["n"]
            pa, pb = a["n"] / tab["n"], b["n"] / boolq["n"]
            comp += (pa - pb) * (ra + rb) / 2
            within += (ra - rb) * (pa + pb) / 2
        total = (
            sum(u[field] for u in tab["by_category"].values()) / tab["n"]
            - sum(u[field] for u in boolq["by_category"].values()) / boolq["n"]
        )
        np.testing.assert_allclose(total, comp + within + unmatched, **CLOSE)
        result[field] = dict(
            tabfact_minus_boolq=total, mix=comp, within=within, unmatched=unmatched
        )
    return result
