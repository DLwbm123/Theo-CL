"""Validate both the original two-batch reference and the selected arc point."""
import csv
from math import isclose, isfinite
from pathlib import Path
import runpy
from statistics import mean, stdev

D = Path(__file__).resolve().parent
BASE = runpy.run_path(str(D.parent/"26"/"review.py"))
SEEDS = (3, 4, 5)
MODES = ("R", "P", "C")
METRICS = ("final_pct", "acquired_pct", "gain_pp", "forgetting_pp", "bwt_pp",
           "old_ce", "damaged_ce", "worst_ce", "old_pct", "last_pct",
           "seconds", "correction_seconds", "epochs", "corrections", "changed", "kept_changes")


def read(name):
    with (D/(name+".csv")).open() as src:
        return [{k: v if k in ("code","arm","ranks","choice") else float(v)
                 for k,v in row.items()} for row in csv.DictReader(src)]


def save(stem, rows):
    with (D/(stem+".csv")).open("w",newline="") as f:
        out = csv.DictWriter(f,list(rows[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def check_row(row):
    if not all(isfinite(x) for x in row.values() if isinstance(x,(int,float))):
        raise ArithmeticError("nonfinite entry")


def check_run(s, mode, raw):
    tables = []
    for table, fields in (("seeds",()), ("trajectory",("after","task")),
                          ("stages",("after",)), ("updates",("task","epoch"))):
        data = {}
        for row in raw[table]:
            check_row(row)
            assert (row["seed"],row["arm"]) == (s,mode)
            key = (s, "joint2", *(row[k] for k in fields))
            assert key not in data
            data[key] = row
        tables.append(data)
    # The original fields describe the pre-selection reference throughout.
    BASE["audit"](*tables,seed_ids=(s,),arms=("joint2",))
    metric = raw["seeds"][0]
    for row in raw["updates"]:
        assert row["attempts"] == 8*row["eligible"] and row["eligible"] <= row["reference"]
        assert 0 <= row["feasible"] <= row["attempts"]
        for prefix in ("p_", "c_"):
            assert row[prefix+"k"] in range(9)
            assert (row[prefix+"k"] > 0) == (row["feasible"] > 0)
            if row[prefix+"k"]:
                assert row[prefix+"current"] > 0 and row[prefix+"history"] > 0
                assert row[prefix+"error"] <= 1e-7
                assert min(row[prefix+"da"], row[prefix+"db"]) >= 1e-7
        assert row["p_current"] <= row["c_current"]+1e-12
        assert row["p_history"] >= row["c_history"]-1e-12
        assert row["p_history"]*row["p_current"] >= row["c_history"]*row["c_current"]-1e-12
        assert row["chosen"] == (0 if mode=="R" else row[mode.lower()+"_k"])
        ratio = 1 if mode=="R" else row[mode.lower()+"_history"]
        assert isclose(row["q_written"],row["q_reference"]*ratio,abs_tol=1e-12)
    for stage in raw["stages"]:
        changed = [row for row in raw["updates"] if row["task"] == stage["after"] and row["chosen"]]
        assert stage["changed"] == len(changed)
        assert stage["kept_changes"] == sum(row["epoch"]<=stage["selection"] for row in changed)
    for k in ("changed","kept_changes"):
        assert sum(row[k] for row in raw["stages"]) == metric[k]
    return metric


def probe_rows(rows, seeds):
    table = {}
    for row in rows:
        check_row(row)
        key = row["seed"],row["task"],row["choice"]
        assert key not in table
        table[key] = row
    assert len(table)==len(seeds)*27
    result = []
    for s in seeds:
        for j in range(2,11):
            p,c = (table[s,j,m] for m in ("P","C"))
            assert p["history"]>=c["history"]-1e-12
            for left,right in (("P","R"),("P","C"),("C","R")):
                x,y = table[s,j,left],table[s,j,right]
                result.append(dict(seed=s,task=j,left=left,right=right,
                                   distinct=int(x["k"]!=y["k"]),
                                   **{k:x[k]-y[k] for k in ("current","history","old_ce",
                                                              "current_ce","old_pct","current_pct")}))
    return result


def main():
    raw = {k:read(k) for k in ("seeds","trajectory","stages","updates")}
    assert [len(raw[k]) for k in ("seeds","trajectory","stages")] == [9,585,90]
    assert all(r["seed"] in SEEDS and r["arm"] in MODES for rows in raw.values() for r in rows)
    metrics, pairs, summaries = {}, [], []
    for s in SEEDS:
        first = []
        for mode in MODES:
            run = {k:[r for r in rows if (r["seed"],r["arm"])==(s,mode)] for k,rows in raw.items()}
            metrics[s,mode] = check_run(s,mode,run)
            first.append(next(r for r in run["trajectory"] if r["after"]==r["task"]==1))
        for k in ("loss","accuracy_pct"):
            assert len({r[k] for r in first})==1
        for left,right in (("P","R"), ("P","C"), ("C","R")):
            r = {k:metrics[s,left][k]-metrics[s,right][k] for k in METRICS}
            pairs.append(dict(seed=s,left=left,right=right,retention_pp=.9*r["bwt_pp"],**r))
    for m in MODES:
        row = dict(arm=m)
        for k in METRICS:
            v = [metrics[s,m][k] for s in SEEDS]
            row[k], row[k+"_sd"] = mean(v), stdev(v)
        summaries.append(row)
    probes = probe_rows(read("probes"),SEEDS)
    save("summary",summaries)
    save("pairs",pairs)
    save("matched",probes)
    print("verified",len(metrics),len(raw["stages"]),len(raw["trajectory"]),len(raw["updates"]),len(probes))


if __name__ == "__main__":
    main()
