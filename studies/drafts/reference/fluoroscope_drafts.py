"""Exact three-reader x three-draft analysis. Python 3.10+ and NumPy.

python fluoroscope_drafts.py --self-test
python fluoroscope_drafts.py --plan pilot_blind.jsonl
python fluoroscope_drafts.py --score frozen_tabfact.jsonl
python fluoroscope_drafts.py --score frozen_boolq.jsonl

One JSON object per independent source, one corpus per file. Example (invented):
{"id":"i1","group":"t1","votes":[[1,0,0],[1,1,0],[1,0,1]],"label":1}

Rows = reviewers, columns = draft IDs. 1 means YES, 0 NO, null a failed
judgment. Preserve all positions including duplicate drafts. Omit label entirely
for --plan. Optional fields for --score, each present on all rows or none:
drafts: three draft verdicts, blind: three unaided reader verdicts,
pooled: one pilot-selected reader's verdict seeing all three drafts together,
signals: 3 x 2 reader verdicts under advice NO (col 0) and YES (col 1).
bits: optional 3 x 3 responses to the three natural draft verdicts alone.
When drafts and signals are supplied, bits are derived automatically and an
explicit bits matrix must agree. Use the same anonymous verdict-only prompt.
Use only binary values or null. The same per-reader response can be reused for
identical verdict-only prompts under deterministic decoding. Reader index order
must be fixed across records. Source groups must be unique within each run.
Do not pass outcome-dependent subsets or merge datasets. No network access.
"""
import argparse
from itertools import permutations, product
import json
from statistics import NormalDist
import math
import numpy as np

PERMS = np.asarray(list(permutations(range(3))))
SHARED = np.repeat(np.arange(3)[:, None], 3, axis=1)
IID = np.asarray(list(product(range(3), repeat=3)))
INDEX = np.arange(3)
NORM = NormalDist()
Z = NORM.inv_cdf(.975) + NORM.inv_cdf(.8)
SHAPES = {"votes": (3,3), "signals": (3,2), "bits": (3,3), "drafts": (3,), "blind": (3,), "pooled": ()}


def cells(x, assignment):
    return x[:, INDEX, assignment]


def policies(x):
    """Each map value is (items, possible assignments, panel members)."""
    return {"shared": cells(x, SHARED), "distinct": cells(x, PERMS),
            "iid": cells(x, IID), "one_reader": x}


def yes(panel):
    return (panel.sum(axis=2) >= 2).mean(axis=1)


def accept(panel):
    return (panel == 1).all(axis=2).mean(axis=1)


def d6(x):
    """Six times the probability shift to YES, computed with integer counts."""
    return ((cells(x, PERMS).sum(axis=2) >= 2).sum(axis=1)
            - 2 * (cells(x, SHARED).sum(axis=2) >= 2).sum(axis=1))


def read(path, planning):
    with open(path, encoding="utf8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    if len(rows) < 2:
        raise ValueError("Need at least two independent groups.")
    for k in ("id", "group"):
        keys = [r[k] for r in rows]
        if not all(isinstance(v, str) and v.strip() for v in keys) or len(set(keys)) != len(rows):
            raise ValueError(f"Use exactly one item per group and distinct nonempty strings for {k}.")
    if planning and any(set(r) != {"id", "group", "votes"} for r in rows):
        raise ValueError("Plan mode accepts only id, group, votes. Do not supply labels.")
    def binary(z):
        return type(z) is int and z in (0,1)
    data = {}
    for k, shape in SHAPES.items():
        if k != "votes" and not any(k in r for r in rows):
            continue
        raw = np.array([r[k] for r in rows], dtype=object)
        if raw.shape != (len(rows),) + shape or not all(
                z is None or binary(z) for z in raw.ravel()):
            raise ValueError(f"Invalid binary values or shape for {k}.")
        data[k] = np.array([-1 if z is None else z for z in raw.ravel()],
                           dtype=np.int8).reshape(raw.shape)
    if not planning:
        if not all(binary(r["label"]) for r in rows):
            raise ValueError("Need a 0/1 reference per row.")
        data["label"] = np.asarray([r["label"] for r in rows], dtype=int)
    return data


def completion_bounds(x):
    """Bounds for d in units of 1/6 under arbitrary binary cell completions."""
    lo = np.empty(len(x), dtype=int)
    hi = np.empty(len(x), dtype=int)
    valid = (x >= 0).all(axis=(1,2))
    lo[valid] = hi[valid] = d6(x[valid])
    for i in np.flatnonzero(~valid):
        mask = x[i] < 0
        variants = np.array(list(product((0,1), repeat=int(mask.sum()))))
        v = np.repeat(x[i:i+1], len(variants), axis=0)
        v[:, mask] = variants
        r = d6(v)
        lo[i], hi[i] = r.min(), r.max()
    return valid, lo, hi


def plan(x):
    ok, lo, hi = completion_bounds(x)
    magnitude = np.maximum(abs(lo), abs(hi))/6
    # E[d^2] bounds Var(d). One-sided Hoeffding allowance on [0,1/9]
    # assumes independent bounded draws from the planning population.
    upper = min(1/9, float(np.mean(magnitude**2)) + math.sqrt(math.log(20)/(2*len(x)))/9)
    requested = max(1200, 100*math.ceil(Z**2*upper/.01**2/100))
    n = min(4000, requested)
    return {"groups":len(x), "complete":int(ok.sum()),
            "pilot_absolute_effect_ceiling_pp":float(100*magnitude.mean()),
            "pilot_rms_upper":math.sqrt(upper), "requested_fresh_groups":requested,
            "planned_after_cap":n, "capped":requested > n,
            "approx_mde_pp_at_plan":100*Z*math.sqrt(upper/n),
            "qualification":"Planning only. Check eligible groups and actual compute. Do not extrapolate the finite ceiling."}


def rare_ceiling(n, k):
    """One-sided 95% Clopper-Pearson rate cap times 1/3, in pp.
    For rare nonzeros on independent, identically distributed complete items.
    Bounds |mean| in the sampling population, not uncertainty due to missing cells.
    """
    if k == n:
        return 100/3
    left, right = 0., 1.
    for _ in range(64):
        p = (left+right)/2
        if p == 1.:
            break
        prob = (1-p)**n
        cdf = prob
        for j in range(1,k+1):
            prob *= (n-j+1)*p/(j*(1-p))
            cdf += prob
        if cdf > .05:
            left = p
        else:
            right = p
    return 100*right/3


def paired_summary(effect, reps=5000, seed=271901):
    """Paired bootstrap of independent groups. Exact reduction to support counts."""
    vals, counts = np.unique(np.round(effect, 12), return_counts=True)
    n = len(effect)
    f = np.random.default_rng(seed).multinomial(n, counts/n, size=reps)
    ci = np.percentile(100 * (f @ vals) / n, [2.5, 97.5])
    return {"n":n, "gain_pp":float(100*effect.mean()), "paired_percentiles_pp":ci.tolist(),
            "helped":int(sum(effect > 1e-10)), "hurt":int(sum(effect < -1e-10)),
            "unchanged":int(sum(abs(effect) <= 1e-10))}


def rates(a, y):
    sel = (a >= 0).all(axis=-1)
    approval = (a == 1).all(axis=-1)
    correct = (a.sum(axis=-1) >= 2) == y[:, None]
    def cond(v, m):
        return float(v[m].mean()) if m.any() else None
    return {"coverage":float(sel.mean()), "majority_agreement_when_answered":cond(correct, sel),
            "wrong_unanimous_yes_per_1000":float(1000*(approval & (y[:,None]==0)).mean()),
            "unanimous_yes_given_negative":cond(approval, y==0),
            "unanimous_yes_given_positive":cond(approval, y==1),
            "review_if_not_unanimous_yes":float(1-approval.mean())}


def stress(signals, y, p):
    """p = hypothetical error probability of each upstream recommendation.
    Average all eight patterns. No independence assumption about reader models.
    Assumes stable, isolated responses. Conditional on item, the simulated
    recommendation errors are either one shared draw or three independent draws.
    """
    patterns = np.array(list(product((0,1), repeat=3)), dtype=int)
    rec = y[:,None,None] ^ patterns[None,:,:]
    response = signals[np.arange(len(y))[:,None,None], INDEX, rec]
    correct = response == y[:,None,None]
    maj = correct.sum(axis=2) >= 2
    k = patterns.sum(axis=1)
    independent = np.power(p,k)*np.power(1-p,3-k)
    common = np.zeros(8)
    common[0], common[7] = 1-p, p
    np.testing.assert_allclose(np.einsum("ijk,j->ik",correct,independent),
                               np.einsum("ijk,j->ik",correct,common), atol=1e-12)
    a, b = maj @ common, maj @ independent
    return a, b


def unanimous_changes(ps, ok, y, d):
    # Expected #correct = 1 - P(all wrong) + P(majority right) + P(all right).
    def outcomes(name):
        hits = (ps[name][ok] == y[ok,None,None]).sum(axis=2)
        return np.stack([(hits == k).mean(1) for k in (0,3)])
    wrong, right = outcomes("distinct") - outcomes("shared")
    np.testing.assert_allclose(wrong-right,d,atol=1e-12)
    return {"change_all_wrong_pp":float(100*wrong.mean()),
            "change_all_right_pp":float(100*right.mean())}


def score_signals(data):
    y = data["label"]
    out = {}
    if "signals" in data:
        # The controlled study does not require a complete natural grid.
        t = data["signals"]
        complete = (t >= 0).all((1,2))
        out["stress_matched_n"] = int(complete.sum())
        if complete.sum() >= 2:
            sig, ref = t[complete], y[complete]
            curve = []
            for p in (0., .10, .25, .40, .50, .75, 1.):
                shared, independent = stress(sig,ref,p)
                curve.append({"advice_error_rate":p, "shared_accuracy":float(shared.mean()),
                              "independent_accuracy":float(independent.mean()),
                              "gain_pp":float(100*(independent-shared).mean())})
                if p == .25:
                    out["stress_p25_drivers"] = drivers(sig,ref,independent-shared)
                    out["stress_p25_independent_minus_shared"] = paired_summary(independent-shared)
            out["stress_curve_descriptive"] = curve
            out["follows_either_advice_by_reader"] = ((sig[:,:,0]==0) & (sig[:,:,1]==1)).mean(0).tolist()
            out["reverses_either_advice_by_reader"] = ((sig[:,:,0]==1) & (sig[:,:,1]==0)).mean(0).tolist()
            if "blind" in data:
                matched = complete & (data["blind"]>=0).all(1)
                if matched.sum()>=2:
                    shared, independent = stress(t[matched],y[matched],.25)
                    blind = ((data["blind"][matched].sum(axis=1)>=2)==y[matched]).astype(int)
                    out["stress_p25_shared_minus_blind"] = paired_summary(shared-blind)
                    out["stress_p25_independent_minus_blind"] = paired_summary(independent-blind)
    return out


def drivers(x, y, effect):
    """Partition the effect, retaining all directions and stable cases.
    Works with two or three columns. This is descriptive accounting.
    """
    moving = (x.max(2) != x.min(2))
    n = moving.sum(1)
    fixed_right = ((x[:,:,0]==y[:,None]) & ~moving).sum(1) == 1
    centered = x - x.mean(2,keepdims=True)
    cov = sum((centered[:,a]*centered[:,b]).mean(1) for a,b in ((0,1),(1,2),(0,2)))
    masks = {"zero_or_one_changes": n<=1, "all_three_change": n==3}
    for aligned, condition in [("together",cov>0),("opposed",cov<0),("uncorrelated",cov==0)]:
        for tag, correct in [("right",fixed_right),("wrong",~fixed_right)]:
            masks["two_"+aligned+"_stable_"+tag] = (n==2) & condition & correct
    np.testing.assert_array_equal(np.sum(list(masks.values()),axis=0),np.ones(len(x)))
    np.testing.assert_allclose(effect[n<=1],0,atol=1e-12)
    if x.shape[2]==3:
        pred = np.where(fixed_right,1,-1)*1.5*cov
        np.testing.assert_allclose(pred[n==2],effect[n==2],atol=1e-12)
    return {name: {"n":int(mask.sum()), "contribution_pp":float(100*effect[mask].sum()/len(x))}
            for name,mask in masks.items() if mask.any()}


def score(data):
    x, y = data["votes"], data["label"]
    ok, lo, hi = completion_bounds(x)
    if ok.sum() < 2:
        return {"groups":len(y), "incomplete":int((~ok).sum()),
                "primary_unavailable":"Fewer than two complete natural grids.",
                **score_signals(data)}
    sign = 2*y-1
    d = sign[ok]*d6(x[ok])/6
    ps = policies(x)
    delta = {k: sign[ok]*(yes(a[ok])-yes(ps["shared"][ok])) for k,a in ps.items()}
    np.testing.assert_allclose(delta["distinct"], d, atol=1e-12)
    out = {"groups":len(y), "incomplete":int((~ok).sum()),
           "primary_distinct_minus_shared":paired_summary(d),
           "all_item_binary_completion_bounds_pp":[float(100*np.mean(np.where(y, lo, -hi))/6),
                                                   float(100*np.mean(np.where(y, hi, -lo))/6)],
           "complete_majority_agreement":{k:float(np.where(y[ok], yes(a[ok]),1-yes(a[ok])).mean())
                                          for k,a in ps.items()},
           "operational_including_deferrals":{k:rates(a,y) for k,a in ps.items()},
           "iid_minus_shared":paired_summary(delta["iid"]),
           "one_reader_minus_shared":paired_summary(delta["one_reader"]),
           "distinct_minus_one_reader":paired_summary(delta["distinct"]-delta["one_reader"]),
           "absolute_gain_ceiling_pp":float(100*np.abs(d).mean())}
    k = int((d!=0).sum())
    if k < 20:
        out["rare_changes_absolute_population_ceiling_pp_95_iid"] = rare_ceiling(len(d),k)
    out.update(score_signals(data))
    out["natural_drivers"] = drivers(x[ok],y[ok],d)
    fixed = x[ok].max(2) == x[ok].min(2)
    out["exactly_two_vary_by_stable_reader"] = []
    for j in range(3):
        ix = (fixed.sum(axis=1) == 1) & fixed[:,j]
        out["exactly_two_vary_by_stable_reader"].append({
            "reader_index":j, "n":int(ix.sum()),
            "contribution_pp":float(100*d[ix].sum()/len(d)),
            "stable_correct_n":int((x[ok][ix,j,0] == y[ok][ix]).sum())})
    out["unanimity_identity"] = unanimous_changes(ps,ok,y,d)
    if "signals" in data:
        if "drafts" in data:
            rec = data["drafts"]
            lookup = np.take_along_axis(data["signals"], np.maximum(rec[:,None,:],0), axis=2)
            lookup = np.where(rec[:,None,:] < 0,-1,lookup)
            if "bits" in data and not np.array_equal(data["bits"],lookup):
                raise ValueError("bits disagree with signals and draft verdicts.")
            data = dict(data,bits=lookup)
    for key in ("drafts","blind","pooled","bits"):
        if key not in data:
            continue
        k = data[key]
        valid = ok & (k.reshape(len(k), -1) >= 0).all(1)
        out[key+"_matched_n"] = int(valid.sum())
        if valid.sum() < 2:
            continue
        t = k[valid]
        s = sign[valid]
        if key == "bits":
            out["full_minus_verdict_only_interaction"] = paired_summary(
                s * (d6(x[valid])-d6(t))/6)
            out["verdict_only_distinct_minus_shared"] = paired_summary(s*d6(t)/6)
        else:
            v = t if key == "pooled" else (t.sum(1) >= 2).astype(int)
            out["distinct_minus_"+key] = paired_summary(s*(yes(ps["distinct"][valid])-v))
            if key == "blind":
                out["blind_single_accuracies"] = (t==y[valid,None]).mean(0).tolist()
                out["distinct_minus_blind_singles"] = [
                    paired_summary(s*(yes(ps["distinct"][valid])-t[:,j])) for j in range(3)]
            if key == "pooled":
                out["four_call_pooled_minus_shared"] = paired_summary(s*(v-yes(ps["shared"][valid])))
            if key == "drafts":
                copy_delta = v-t.mean(1)
                out["routing_effect_minus_pure_copying"] = paired_summary(s*(d6(x[valid])/6-copy_delta))
    return out


def test():
    x = np.array(list(product((0,1), repeat=9)), dtype=np.int8).reshape(-1,3,3)
    np.testing.assert_allclose(rare_ceiling(1200,0),100*(1-.05**(1/1200))/3)
    for a in policies(x).values():
        np.testing.assert_allclose(a.mean((1,2)), x.mean((1,2)), atol=1e-12)
    for a in (PERMS, SHARED, IID):
        for j in range(3):
            assert np.unique(a[:,j], return_counts=True)[1].tolist() == [len(a)//3]*3
    ys = d6(x)
    assert np.unique(ys, return_counts=True)[1].tolist() == [48,96,224,96,48]
    for i,b in enumerate(x):
        def majority(p):
            return int(sum(b[j,p[j]] for j in range(3)) >= 2)
        for y in (0,1):
            r = sum(majority(p)==y for p in permutations(range(3)))
            r -= 2*sum(majority((k,k,k))==y for k in range(3))
            assert r == (2*y-1)*ys[i]
    assert np.array_equal(d6(1-x),-ys)
    assert (d6(np.repeat(x[:,:,:1],3,axis=2)) == 0).all()
    y = np.arange(len(x)) % 2
    trial = score(dict(votes=x, bits=x, blind=x[:,0,:], drafts=x[:,1,:], pooled=y, label=y))
    assert trial["full_minus_verdict_only_interaction"]["gain_pp"] == 0
    empty = np.full((1,3,3),-1)
    _,lo,hi = completion_bounds(empty)
    assert (lo[0],hi[0]) == (-2,2)
    assert plan(x)["planned_after_cap"] <= 4000
    signals = np.array(list(product((0,1), repeat=6))).reshape(-1,3,2)
    labels = np.arange(64) % 2
    for p in (0.,.25,1.):
        a,b = stress(signals,labels,p)
        if p in (0.,1.):
            np.testing.assert_allclose(a,b)
    copy = np.broadcast_to([0,1],(64,3,2))
    a,b = stress(copy,labels,.25)
    np.testing.assert_allclose(a,.75)
    np.testing.assert_allclose(b,.84375)
    simulated = score(dict(votes=x[:64],signals=signals,label=labels,drafts=x[:64,0,:]))
    stress_only = score(dict(votes=np.full_like(x[:64],-1),signals=signals,label=labels))
    assert stress_only["stress_matched_n"] == 64
    assert simulated["bits_matched_n"] == 64
    assert simulated["stress_matched_n"] == 64
    toy = np.array([[[0,1],[0,1],[1,1]],[[0,1],[0,1],[0,0]]])
    a,b = stress(toy,np.array([1,1]),.25)
    np.testing.assert_allclose(a,[.75,.75])
    np.testing.assert_allclose(b,[.9375,.5625])
    print("Passed all 64 advice-response matrices, copying benchmark and unanimity identity.")
    print("Passed 512 binary matrices x 2 reference directions, marginal balance, null and missing-cell checks.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--plan")
    inputs.add_argument("--score")
    inputs.add_argument("--self-test", action="store_true")
    opt = parser.parse_args()
    if opt.self_test:
        test()
    elif opt.plan:
        print(json.dumps(plan(read(opt.plan, True)["votes"]), indent=2))
    else:
        print(json.dumps(score(read(opt.score, False)), indent=2))
