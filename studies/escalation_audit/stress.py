"""Sensitivity analyses. All changes to observations here are explicitly artificial."""

from dataclasses import replace

import numpy as np

from .bank import public
from .design import plans
from .exact import SCALES, exact_operating
from .feedback import NEW, OLD, Feedback


def label_bounds(bank, new):
    """Sharp worst-case contamination of up to k input references, votes fixed."""
    a, b = bank.actions(OLD), bank.actions(new)
    d = bank.change(new)
    lo = -((a >= 0) & (a != b)).astype(float)
    hi = ((b >= 0) & (a != b)).astype(float)
    # At least two answer options. Turn an automatic action correct or wrong.
    loss = np.sort(d - lo)[::-1].cumsum()
    gain = np.sort(hi - d)[::-1].cumsum()
    k = np.flatnonzero((loss if d.sum() > 0 else gain) >= abs(d.sum()))
    first = (int(k[0] + 1) if len(k) else None) if d.sum() else 0
    rows = []
    for eps in (0.0, 0.001, 0.005, 0.01, 0.02, 0.05):
        n = int(np.floor(bank.n * eps))
        change = (b >= 0).mean() - (a >= 0).mean()
        symmetric = (1 - eps) * d.mean() + eps * (
            change - d.mean() / (bank.classes - 1)
        )
        rows.append(
            {
                "fraction": eps,
                "allowed": n,
                "delta": d.mean(),
                "min_to_zero": first,
                "low": d.mean() - (loss[n - 1] / bank.n if n else 0),
                "high": d.mean() + (gain[n - 1] / bank.n if n else 0),
                "uniform_flip": symmetric,
            }
        )
    return rows


def broken(bank, cfg):
    """A/A clones, plus actual A/B with explicitly perturbed feedback."""
    if bank.roster == "archive":
        return []
    same = replace(
        bank, votes=np.column_stack([bank.votes[:, OLD], bank.votes[:, OLD]])
    )
    out = []
    for design in ("bridge", "links", "pairs_fit", "sparse8", "lean", "eight"):
        p = plans(cfg)[design]
        for arm, b in (("AA", same), ("AB", bank)):
            delta = b.change().mean()
            v = np.array([p.score(b.emit(r)) for r in p.arms])
            # Reversing archive order reverses this artificial exposure trend.
            # Sum of perturbations to assignment probabilities is zero per item.
            trend = np.linspace(-1, 1, b.n)
            slope = np.r_[1.0, -1.0, np.zeros(len(p.p) - 2)]
            drift = (slope / np.array(p.p)) @ v
            basecoef = sum(z.var() / w for z, w in zip(v, p.p, strict=True))
            # Perturb just the new endpoint's labels towards its final role.
            s = b.emit(NEW)
            label = s.label.copy()
            mask = s.handoff & (s.votes[:, -1] >= 0)
            label[mask] = s.votes[mask, -1]
            biased = p.score(Feedback(NEW, s.votes, label))
            label_effect = (biased - v[1]).mean()
            # Intermediate arms lose the last vote together with probability eps.
            # Neither endpoint changes. Re-apply handoff and re-expose accordingly.
            altered = 0.0
            blind = 0.0
            extra = 0.0
            for i, r in enumerate(p.arms):
                signal = b.emit(r)
                hand = signal.handoff
                extra += (v[i] ** 2 @ hand) / (b.n * p.p[i])
                blind += v[i] @ hand / b.n
                if i >= 2:
                    x = b.votes.copy()
                    x[:, r[-1]] = -1
                    altered += (p.score(replace(b, votes=x).emit(r)) - v[i]).mean()
            for eps in (0.01, 0.05, 0.20):
                out.append(
                    {
                        "design": design,
                        "contrast": arm,
                        "probability": eps,
                        "target": delta,
                        "force_to_last_bias": eps * label_effect,
                        "labels_changed_per_input": eps
                        * p.p[1]
                        * (label != s.label).mean(),
                        "missing_role_bias": eps * altered,
                        "order_bias": eps * min(p.p[:2]) * (trend @ drift) / b.n,
                        "missing_label_naive_bias": -eps * blind,
                        "coefficient": basecoef,
                        "corrected_mcar": basecoef + eps / (1 - eps) * extra,
                    }
                )
    return out


def proxy(roster):
    rows = []
    for threshold, strict in ((0.4, False), (0.5, False), (0.5, True), (0.6, False)):
        b = public("jigsaw", roster, threshold=threshold, strict=strict)
        rows.append(
            {
                "roster": roster,
                "threshold": threshold,
                "strict": strict,
                "positive": b.truth.mean(),
                "old": b.wrong(OLD).mean(),
                "new": b.wrong(NEW).mean(),
                "delta": b.change().mean(),
            }
        )
    return rows


def rare(cfg):
    rows = []
    for kind in ("sparse8", "lean"):
        n = cfg["horizons"]["iid_" + kind]
        for q in (0.0, 1e-5, 0.0005, 0.005, 0.01, 0.05, 0.15, 0.25, 0.5):
            for d in (0.0, 0.005, 0.01, 0.02):
                if d > SCALES[kind] * q + 1e-14:
                    rows.append(
                        {
                            "design": kind,
                            "n": n,
                            "activity": q,
                            "shift": d,
                            "compatible": False,
                        }
                    )
                    continue
                a, b, c = exact_operating(n, d, q, kind)
                rows.append(
                    {
                        "design": kind,
                        "n": n,
                        "activity": q,
                        "shift": d,
                        "compatible": True,
                        "decisive": a,
                        "wrong": b,
                        "undecided": c,
                    }
                )
    return rows
