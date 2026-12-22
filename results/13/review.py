"""Audit the public loss decomposition using the recorded points and study 12."""
import csv
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
ARMS = ("sample", "center", "full")
TERMS = ("proxy", "linear_diff", "kl_error", "residual_error", "data_diff")


def read(path):
    with path.open() as f:
        return [{k: (v if k in ("arm", "status", "phase") else float(v) if v else None)
                 for k, v in row.items()} for row in csv.DictReader(f)]


def check(a, b, tolerance=1e-9):
    if not abs(a-b) <= tolerance:
        raise ValueError((a, b))


def save(name, rows):
    with (ROOT/name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=rows[0])
        out.writeheader()
        out.writerows(rows)


def main():
    pts, events, scores = [read(ROOT/(n+".csv")) for n in ("points", "blocks", "seeds")]
    assert (len(pts), len(events), len(scores)) == (4869, 2430, 9)
    previous = ROOT.parent/"12"
    ref = {(r["seed"], r["block"]): r for r in read(previous/"blocks.csv")
           if r["task"]==2 and r["arm"]=="mean"}
    ends = {(r["seed"], r["arm"], r["task"]): r for r in read(previous/"trajectory.csv")
            if r["after"]==2}
    assert len(ref)==810
    summary = json.loads((ROOT/"summary.json").read_text())
    epochs, audited = [], {}
    for seed in range(3):
        for arm in ARMS:
            def subset(rows):
                return [r for r in rows if (r["seed"], r["arm"]) == (seed, arm)]
            points = {p["point"]: p for p in subset(pts)}
            steps = {e["block"]: e for e in subset(events)}
            score, = subset(scores)
            assert len(points)==541 and len(steps)==270
            a, b = points[0], points[540]
            check(a["sample_kl"], 0)
            check(a["q0"], 0)
            check(a["old_ce"], ends[seed, "base", 1]["loss"] - ends[seed, "base", 1]["change"])
            check(a["new_pct"], ends[seed, "base", 2]["pre_pct"])
            if arm == "sample":
                for j, side in enumerate(("old", "new"), 1):
                    check(b[side+"_ce"], ends[seed, "mean", j]["loss"], 1e-7)
                    check(b[side+"_pct"], ends[seed, "mean", j]["accuracy_pct"], 1e-7)

            raw = []
            for block in range(1, 271):
                last, pre, post = [points[i] for i in (2*block-2, 2*block-1, 2*block)]
                assert pre["phase"]=="before" and post["phase"]=="after"
                assert pre["block"] == post["block"] == block
                row = steps[block]
                if arm=="sample":
                    prior = ref[seed, block]
                    assert prior["status"]==row["status"]
                    for now, key in (("radius", "radius"), ("proposed_step", "step"),
                                     ("proposed_q", "proxy_mean"),
                                     ("proposed_train_change", "loss_change")):
                        check(row[now], prior[key], 1e-7)
                def diff(field):
                    return post[field] - pre[field]
                values = dict(regular=pre["old_ce"]-last["old_ce"], correction=diff("old_ce"),
                              proxy=diff("linear_used")+diff("q0"),
                              linear_diff=diff("linear_sample")-diff("linear_used"),
                              kl_error=diff("sample_kl")-diff("q0"),
                              residual_error=diff("sample_ce")-diff("sample_kl")-diff("linear_sample"),
                              data_diff=diff("old_ce")-diff("sample_ce"),
                              new_correction=diff("new_ce"))
                check(sum(values[k] for k in TERMS), values["correction"])
                for k, v in values.items():
                    check(row[k], v)
                if arm=="center":
                    check(pre["linear_used"], 0)
                    check(post["linear_used"], 0)
                if arm=="sample":
                    check(values["linear_diff"], 0)
                if row["proposed_q"] is not None:
                    expectation = ("mismatch" if abs(row["proposed_train_change"])>1e-6 else
                                   "proxy" if row["proposed_q"]>=0 else "accept")
                    assert row["status"] == expectation
                accept = row["status"]=="accept"
                if accept:
                    check(row["proposed_q"], values["proxy"])
                else:
                    for name in ("old_ce", "new_ce", "old_pct", "new_pct", "sample_ce",
                                 "sample_kl", "q0", "linear_used", "linear_sample"):
                        check(diff(name), 0)
                raw.append(dict(accepted=int(accept), harmful=int(accept and diff("old_ce")>0),
                                length=row["proposed_step"] if accept else 0.,
                                **values))
            def combine(rows):
                return {k: sum(r[k] for r in rows) for k in rows[0]}
            for e in range(5):
                group = raw[54*e:54*(e+1)]
                epochs.append(dict(seed=seed, arm=arm, epoch=e+1, **combine(group)))
            tot = combine(raw)
            change = b["old_ce"]-a["old_ce"]
            check(tot["regular"]+tot["correction"], change)
            tot.update(old_change=change, old_start=a["old_ce"], old_final=b["old_ce"],
                       old_pct=b["old_pct"], first_drop=a["old_pct"]-b["old_pct"],
                       new_pct=b["new_pct"], new_gain=b["new_pct"]-a["new_pct"],
                       new_loss_gain=a["new_ce"]-b["new_ce"],
                       final_pct=(b["new_pct"]+b["old_pct"])/2,
                       extra_damage=change-ends[seed, "base", 1]["change"])
            for k, v in tot.items():
                check(score[k], v)
            audited[seed, arm] = tot

    pairs = []
    for arm in ARMS:
        for k, v in summary[arm].items():
            if k=="paired_change_minus_sample":
                for seed in range(3):
                    diff = audited[seed, arm]["old_change"]-audited[seed, "sample"]["old_change"]
                    check(v[seed], diff)
                    if arm!="sample":
                        pairs.append(dict(seed=seed, arm=arm, **{col: audited[seed, arm][col]-
                                          audited[seed, "sample"][col] for col in audited[seed, arm]}))
            else:
                check(mean(audited[s, arm][k] for s in range(3)), v)
    save("epochs.csv", epochs)
    save("pairs.csv", pairs)
    print("verified", len(pts), len(events), len(scores), len(ref), len(epochs))


if __name__ == "__main__":
    main()
