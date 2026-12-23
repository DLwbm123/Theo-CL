"""Reconstruct the step decisions and matched comparisons using saved scalars."""
import csv
import gzip
import json
import math
import runpy
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

import numpy as np

D = Path(__file__).resolve().parent
old = runpy.run_path(str(D.parent/"23"/"review.py"))
check = old["check"]
SEEDS = range(3, 8)
ARMS = ("turn", "start", "one")
CHOICES = ("joint2",) + ARMS
SITES = (1, 68, 135, 203, 270)


def save(key, records):
    with (D/(key+".csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, records[0].keys())
        w.writeheader()
        w.writerows(records)


def read(name, folder=D):
    file = folder/(name+".csv")
    with (file.open() if file.exists() else gzip.open(str(file)+".gz", "rt")) as f:
        for r in csv.DictReader(f):
            row = {k: v if k in ("arm", "decision", "status", "ref_status")
                   else float(v) if v else None for k, v in r.items()}
            assert all(math.isfinite(v) for v in row.values() if isinstance(v, float))
            yield row


def index(name, keys, n, folder=D):
    rows = {}
    for r in read(name, folder):
        k = tuple(r[x] for x in keys.split())
        assert k not in rows and r["seed"] in SEEDS
        rows[k] = r
    assert len(rows) == n
    return rows


def verify(r):
    ref = {k[4:]: v for k, v in r.items() if k.startswith("ref_")}
    residual = old["certificate"](dict(ref, arm="joint2"))
    check(r["before_avg"], ref["before_avg"])
    check(r["before_max"], ref["before_max"])
    assert (r["status"] == "accept") == (ref["status"] == "accept")
    assert r["used"] == (r["decision"] == "rotate")
    assert r["precision_events"] <= r["attempts"] <= 3 and r["peak_double_error"] <= 1e-10
    assert bool(r["precision_events"]) == (r["peak_cast_error"] > 1e-7)
    if r["angle"] is not None:
        m, a, b, h, g, k, t = [r[key] for key in
            ("free_size", "lin_e", "lin_p", "h11", "h12", "h22", "angle")]
        assert 0 <= t <= math.pi and r["orthogonal"] <= 1e-8 and r["full_q_error"] <= 1e-10
        assert r["stationary"] <= 1e-8 and 0 <= r["alignment"] <= 1+1e-8
        check(-b, r["projected_norm"]*r["alignment"])
        if r["arm"] != "start":
            check(r["alignment"], 1., 1e-8)
        def gain(u):
            x, y = m*(math.cos(u)-1.), m*math.sin(u)
            return -(a*x+b*y+.5*h*x*x+g*x*y+.5*k*y*y)
        A, B, C, F = m*a-m*m*h, m*b-m*m*g, m*m*(k-h), m*m*g
        # Independently evaluate the real stationary points and both ends.
        roots = np.polynomial.polynomial.polyroots([B+F, 2*(C-A), -6*F, -2*(A+C), F-B])
        angles = [0., math.pi] + [2*math.atan(v.real) for v in roots
                                   if v.real >= 0 and abs(v.imag) <= 1e-7*(1+abs(v.real))]
        check(max(map(gain, angles)), gain(t))
        check(gain(t), r["predicted"])
        sn, cs = math.sin(t), math.cos(t)
        deriv = -A*sn+B*cs+C*sn*cs+F*(cs*cs-sn*sn)
        gap = abs(deriv) if 0 < t < math.pi else max(0., deriv if t else -deriv)
        assert gap <= 1e-8*max(abs(A), abs(B), abs(C), abs(F), 1e-14)
        if r["attempts"]:
            check(r["angle_used"], t/2**(r["attempts"]-1))
            check(r["trial_gain"], gain(r["angle_used"]))
        if r["trial_step"] is not None:
            assert r["trial_direct"] <= 1e-8 and r["trial_norm_error"] <= 1e-7
            check(r["trial_step"], ref["step"], 1e-7)
            a1, b1 = r["trial_train"], r["trial_other"]
            decision = ("first" if max(abs(a1), abs(a1-ref["train_change"])) > 1e-6 else
                        "second" if r["arm"] != "one" and max(b1, abs(b1-ref["other_change"])) > 1e-6 else
                        "proxy" if r["trial_mean"] >= ref["mean_q"] else "rotate")
            assert r["decision"] == decision and (r["used"] or r["attempts"] == 3)
    for k, trial in zip(("step", "train_change", "other_change", "mean_q", "max_q", "total_q"),
                        ("step", "train", "other", "mean", "max", "worst_shift")):
        check(r[k], r["trial_"+trial] if r["used"] else ref[k] if r["status"] == "accept" else 0.)
    return residual


def boundary(s, arm, t, batch, stage, prior):
    res = [verify(r) for r in batch]
    good = [r for r in batch if r["status"] == "accept"]
    assert stage["blocks"] == len(batch) and stage["accepted"] == len(good)
    summary = dict(seed=s, arm=arm, after=t, accepted=len(good), rotated=sum(r["used"] for r in good),
                   path=sum(r["step"] for r in good), attempts=sum(r["attempts"] for r in batch),
                   precision_events=sum(r["precision_events"] for r in batch),
                   max_residual=max(res, default=0.), seconds=stage["seconds"])
    for k in ("change", "held_kl", "proxy"):
        values = [r[k] for r in prior]
        summary[k+"_avg"] = mean(values) if values else 0.
        summary[k+"_max"] = max(values, default=0.)
    if prior:
        end = batch[-1]
        check(end["before_avg"]+end["mean_q"], summary["proxy_avg"], 1e-8)
        check(end["before_max"]+end["total_q"], summary["proxy_max"], 1e-8)
    return summary


def compare_sites(branch, details):
    stats = []
    for arm in ARMS:
        sites = []
        for s in SEEDS:
            for t in range(2, 11):
                for b in SITES:
                    ref = branch[s, "joint2", t, b]
                    v = branch[s, arm, t, b]
                    for r in (v, ref):
                        verify(r)
                        for key in ref:
                            if key.startswith("ref_"):
                                assert r[key] == ref[key]
                        vals = [details[s, r["arm"], t, b, j] for j in range(1, t)]
                        for k, l in (("loss_change", "old_change"), ("kl_change", "kl_change")):
                            check(mean(x[k] for x in vals), r[l])
                    if not v["used"]:
                        for k in ("old_change", "current_change", "kl_change"):
                            check(v[k], ref[k])
                    sites.append(dict(seed=s, block=b, arm=arm, used=v["used"],
                        angle=math.degrees(v["angle"]), alignment=v["alignment"],
                        applied=math.degrees(v["angle_used"]) if v["used"] else 0.,
                        projected=v["projected_norm"], prediction=v["predicted"],
                        gain=ref["mean_q"]-v["mean_q"], old=v["old_change"]-ref["old_change"],
                        kl=v["kl_change"]-ref["kl_change"], current=v["current_change"]-ref["current_change"],
                        length_error=abs(v["step"]-ref["step"]),
                        a_error=abs(v["train_change"]-ref["train_change"]),
                        b_error=abs(v["other_change"]-ref["other_change"])))
        for section in ("all", "first", "later"):
            for subset in ("all", "rotated"):
                z = [x for x in sites if (section == "all" or (x["block"] == 1) == (section == "first"))
                     and (subset == "all" or x["used"])]
                row = dict(arm=arm, section=section, subset=subset, count=len(z), rotated=sum(x["used"] for x in z))
                for k in ("angle", "alignment", "applied", "projected", "prediction", "gain", "old", "kl", "current"):
                    row[k] = mean(mean(r[k] for r in z if r["seed"] == s) for s in SEEDS if any(r["seed"] == s for r in z))
                    row[k+"_median"] = median(r[k] for r in z)
                for k in ("old", "current", "kl"):
                    row[k+"_lower"] = sum(x[k] < -1e-12 for x in z)
                    row[k+"_higher"] = sum(x[k] > 1e-12 for x in z)
                for k in ("length_error", "a_error", "b_error"):
                    row[k] = max(x[k] for x in z)
                stats.append(row)
    save("local", stats)


def main():
    tr = index("trajectory", "seed arm after task", 825)
    scores = index("seeds", "seed arm", 15)
    stages = index("stages", "seed arm after", 150)
    branch = index("branches", "seed arm task block", 900)
    details = index("details", "seed arm task block old_task", 4500)
    prev = D.parent/"23"
    scores.update(index("seeds", "seed arm", 30, prev))
    trace = index("trajectory", "seed arm after task", 1650, prev)
    origin = index("branches", "seed arm task block", 1350, prev)
    cast = defaultdict(list)
    for r in read("precision"):
        check(r["length"], r["double"], 1e-10)
        assert abs(r["cast"]-r["length"]) > 1e-7 and r["residual"] <= 1e-7
        check(abs(r["repaired"]-r["length"]), r["residual"])
        cast[r["seed"], r["arm"], r["task"], r["block"]].append(r)
    # Use the previous trajectory metric definitions with the new boundary checks.
    recompute = old["recompute"]
    recompute.__globals__["boundary"] = boundary
    boundaries, counts = [], []
    it = read("blocks")
    for s in SEEDS:
        for a in ARMS:
            ev = {}
            for t in range(2, 11):
                for b in range(1, 271):
                    key = (s, a, t, b)
                    v = next(it)
                    assert key == (v["seed"], v["arm"], v["task"], v["block"])
                    ev[key] = v
                    rows = cast.get(key, [])
                    assert len(rows) == v["precision_events"] and sum(x["coordinates"] for x in rows) == v["precision_coords"]
                    if a == "turn" and b in SITES:
                        assert all(branch[key][k] == x for k, x in v.items())
                    if t == 2 and b == 1:
                        for k in ("before_avg", "train_loss", "other_loss", "grad_norm", "perp", "gain"):
                            check(v["ref_"+k], origin[s, "joint2", 2, 1][k])
            for k in ("pre_pct", "pre_loss", "accuracy_pct", "loss"):
                check(tr[s,a,1,1][k], trace[s,"joint2",1,1][k])
            for k, x in recompute(s, a, tr, stages, ev, boundaries).items():
                check(scores[s,a][k], x)
            cnt = Counter(r["decision"] for r in ev.values())
            counts.append(dict(seed=s, arm=a, **{k: cnt[k] for k in
                ("rotate", "skip", "first", "second", "stationary", "domain", "degenerate", "proxy")},
                **{k: max(r[k] or 0 for r in ev.values()) for k in
                ("peak_cast_error", "peak_double_error", "trial_direct", "trial_norm_error", "orthogonal", "full_q_error")},
                stationarity=max(r["stationary"] or 0 for r in ev.values()),
                trials=sum(r["attempts"] for r in ev.values()), path=sum(r["step"] for r in ev.values()),
                precision_events=sum(r["precision_events"] for r in ev.values()),
                precision_coords=sum(r["precision_coords"] for r in ev.values())))
    assert next(it, None) is None and sum(v["precision_events"] for v in counts) == sum(map(len,cast.values()))
    save("boundaries", boundaries)
    save("decisions", counts)
    compare_sites(branch, details)
    summary = json.loads((D/"summary.json").read_text())
    pairs = []
    for key, group in summary.items():
        a, b = key.split("_minus_")
        for i, s in enumerate(SEEDS):
            row = dict(seed=s, left=a, right=b)
            for k in scores[s, b]:
                if k not in ("arm", "seed", "worst_task", "accepted"):
                    row[k] = scores[s,a][k]-scores[s,b][k]
            for k, r in group.items():
                check(row[k], r["differences"][i])
                check(mean(r["differences"]), r["mean"])
            pairs.append(row)
    assert len(pairs) == 55
    save("pairs", pairs)
    print("verified", len(scores)-30, len(boundaries), 36450, len(branch), len(details), len(pairs))


if __name__ == "__main__":
    main()
