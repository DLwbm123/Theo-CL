"""Review the matched-rate panel and compare it with the frozen low-rate runs."""
import csv
from math import isfinite
from pathlib import Path
import runpy
from statistics import mean, stdev

D = Path(__file__).resolve().parent
PREVIOUS = runpy.run_path(str(D.parent/"29"/"review.py"))
BASE = PREVIOUS["BASE"]
SEEDS = (3, 4, 5)
ARMS = {"S": "sgp05", "R": "joint2", "B": "ridge", "P": "joint2"}
TABLES = {"seeds": (), "trajectory": ("after","task"), "stages": ("after",),
          "updates": ("task","epoch")}
FIELDS = ("final_pct", "acquired_pct", "later_acquired_pct", "before_pct", "gain_pp",
          "retention_pp", "forgetting_pp", "bwt_pp", "old_pct", "old_ce", "damaged_ce",
          "worst_ce", "last_pct", "seconds", "epochs", "correction_seconds",
          "corrections", "accepted", "changed", "kept_changes", "history_mib")
PAIRS = (("R","S"), ("B","S"), ("R","B"), ("P","R"), ("P","S"),
         ("R","R01"), ("P","P01"), ("R01","S"), ("P01","S"))


def load(stem):
    with (D/(stem+".csv")).open() as f:
        return [{k: v if k in ("arm","ranks","code") else float(v)
                 for k,v in r.items()} for r in csv.DictReader(f)]


def save(stem, rows):
    with (D/(stem+".csv")).open("w", newline="") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def history_mib(mode, stages):
    """Post-hoc array payload before task 10, incl. cached maps, not peak RAM."""
    layers = ((48,64), (576,128), (512,256), (1024,2048), (2048,2048))
    inputs = sum(n*n for n, _ in layers)
    size = 4*inputs  # FP32 maps in all four arms
    if mode == "S":
        ranks = next(r["ranks"] for r in stages if r["after"] == 9)
        ranks = [int(k) for k in ranks.split("/")]
        assert len(ranks) == len(layers)
        for (n, _), k in zip(layers, ranks):
            assert 0 <= k <= n
            size += 8*(n+1)*k  # FP64 basis and importance on CPU
    else:
        assert mode in ("R", "P", "B")
        size += 8*inputs  # FP64 cumulative moments
        if mode in ("R", "P"):
            size += 9*4*sum(n*d+n*n+d*d for n, d in layers)  # anchors and factors
    return size/2**20


def validate(s, mode, raw, *, low=False):
    assert len(raw["seeds"]) == 1 and len(raw["stages"]) == 10 and len(raw["trajectory"]) == 65
    assert all((r["seed"], r["arm"]) == (s, mode) for group in raw.values() for r in group)
    if not low:
        assert all(x["initial_lr"] == .05 for x in raw["stages"])
        for row in raw["stages"]:
            assert bool(row["ranks"]) == (mode == "S" and row["after"] < 10)
    if mode in ("R","P"):
        PREVIOUS["check_run"](s, mode, raw)
    else:
        assert mode in ("S","B") and not low and not raw["updates"]
        assert all(not r["changed"] and not r["kept_changes"]
                   for r in raw["seeds"]+raw["stages"])
        tables = []
        for name, fields in TABLES.items():
            tab = {}
            for r in raw[name]:
                PREVIOUS["check_row"](r)
                key = (s, ARMS[mode], *(r[k] for k in fields))
                assert key not in tab
                tab[key] = r
            tables.append(tab)
        BASE["audit"](*tables, seed_ids=(s,), arms=(ARMS[mode],))
    metric = dict(raw["seeds"][0])
    metric["history_mib"] = history_mib(mode, raw["stages"])
    trajectory = raw["trajectory"]
    metric["before_pct"] = mean(r["accuracy_pct"] for r in trajectory if r["after"]+1 == r["task"])
    metric["later_acquired_pct"] = mean(r["accuracy_pct"] for r in trajectory
                                       if r["after"] == r["task"] > 1)
    metric["retention_pp"] = .9*metric["bwt_pp"]
    first = next(r for r in trajectory if r["after"] == r["task"] == 1)
    BASE["equal"](metric["before_pct"]+metric["gain_pp"],metric["acquired_pct"])
    BASE["equal"]((9*metric["later_acquired_pct"]+first["accuracy_pct"])/10,metric["acquired_pct"])
    stage = next(r for r in raw["stages"] if r["after"] == 1)
    return metric, (first["accuracy_pct"], first["loss"], stage["epochs"], stage["selection"],
                    stage["validation_loss"], stage["validation_pct"])


def subset(data, s, mode):
    return {name: [r for r in rows if (r["seed"],r["arm"]) == (s,mode)]
            for name, rows in data.items()}


def main():
    high = {k:load(k) for k in TABLES}
    assert [len(high[k]) for k in TABLES][:3] == [12,780,120]
    assert all(r["arm"] in ARMS and r["seed"] in SEEDS for group in high.values() for r in group)
    low = {k:PREVIOUS["read"](k) for k in TABLES}
    metrics, pairs = {}, []
    for s in SEEDS:
        keys = set()
        for m in ARMS:
            metrics[s,m], key = validate(s, m, subset(high,s,m))
            keys.add(key)
        assert len(keys) == 1
        for m in ("R","P"):
            metrics[s,m+"01"], _ = validate(s, m, subset(low,s,m), low=True)
        for a,b in PAIRS:
            delta = {k:metrics[s,a][k]-metrics[s,b][k] for k in FIELDS}
            assert all(isfinite(v) for v in delta.values())
            BASE["equal"](delta["final_pct"],delta["acquired_pct"]+delta["retention_pp"])
            pairs.append(dict(seed=s, left=a, right=b, **delta))
    summary = []
    for m in (*ARMS, "R01", "P01"):
        row = dict(arm=m)
        for k in FIELDS:
            v = [metrics[s,m][k] for s in SEEDS]
            row[k], row[k+"_sd"] = mean(v), stdev(v)
        summary.append(row)
    save("summary", summary)
    save("pairs", pairs)
    print("verified", *(len(v) for v in high.values()), len(pairs))
    for a,b in PAIRS:
        deltas = [p["final_pct"] for p in pairs if (p["left"],p["right"]) == (a,b)]
        print(a, b, round(mean(deltas),3), round(stdev(deltas),3), sum(x>0 for x in deltas))


if __name__ == "__main__":
    main()
