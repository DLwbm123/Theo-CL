"""Recompute the matched speed, accuracy and trajectory comparisons from public scalars."""
import csv
from pathlib import Path
import runpy

HERE = Path(__file__).resolve().parent
BASE = HERE.parent / "26"
CHECKS = runpy.run_path(str(BASE / "review.py"))
KEY = (2, "turn")
LAYOUT = (("seeds", "seed arm"), ("trajectory", "seed arm after task"),
          ("stages", "seed arm after"), ("updates", "seed arm task epoch"))


def read(directory):
    tables = []
    for name, columns in LAYOUT:
        data = CHECKS["load"](name, columns, directory)
        if directory == HERE:
            assert all(k[:2] == KEY for k in data)
        tables.append({k: v for k, v in data.items() if k[:2] == KEY})
    CHECKS["audit"](*tables, seed_ids=(KEY[0],), arms=(KEY[1],))
    summary, trajectory, stages, updates = tables
    return (summary[KEY], *({k[2:]: r for k, r in rows.items()}
                             for rows in (trajectory, stages, updates)))


def write(name, rows):
    with (HERE / (name + ".csv")).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def timing(row):
    n, duration = row["corrections"], row["correction_seconds"]
    total = row["seconds"] if "seconds" in row else row["fit_seconds"] + row["memory_seconds"]
    return dict(total_s=total, correction_s=duration, other_s=total-duration,
                correction_ms=1000*duration/n if n else None, epochs=int(row["epochs"]),
                corrections=int(n), rotated=int(row["rotated"]), retained=int(row["kept_rotations"]))


def paired(a, b):
    x, y = timing(a), timing(b)
    return {**{"original_"+k: v for k, v in x.items()}, **{"optimized_"+k: v for k, v in y.items()},
            **{"ratio_"+k: x[k]/y[k] if y[k] and x[k] is not None else None
               for k in ("total_s", "correction_s", "correction_ms")}}


def main():
    before, a, old, u = read(BASE)
    after, b, new, v = read(HERE)
    # The original shared the first task. The optimized run trains it anew.
    # A first-task discrepancy would precede the first correction.
    for k in ("epochs", "selection", "validation_pct", "validation_loss"):
        CHECKS["equal"](old[1,][k], new[1,][k])
    for k in ("accuracy_pct", "loss"):
        CHECKS["equal"](a[1, 1][k], b[1, 1][k])
    assert a.keys() == b.keys()
    stages = []
    for j in range(1, 11):
        x, y = old[j,], new[j,]
        stages.append(dict(task=j, **paired(x, y),
                           original_selection=int(x["selection"]), optimized_selection=int(y["selection"]),
                           original_final_pct=a[10, j]["accuracy_pct"], optimized_final_pct=b[10, j]["accuracy_pct"],
                           delta_pp=b[10, j]["accuracy_pct"]-a[10, j]["accuracy_pct"],
                           acquired_delta_pp=b[j, j]["accuracy_pct"]-a[j, j]["accuracy_pct"],
                           final_ce_delta=b[10, j]["loss"]-a[10, j]["loss"]))
    write("tasks", stages)
    shared = sorted(u.keys() & v.keys())
    assert shared
    same_choice = ("reference", "rotated", "tries", "code")
    fields = ("angle", "q_reference", "q_final", "length", "first", "second", "match_a", "match_b")
    decisions = [i for i in shared if any(u[i][k] != v[i][k] for k in same_choice)]
    drifts = {k: max(abs(u[i][k]-v[i][k]) for i in shared) for k in fields}
    gap = [abs(a[i]["accuracy_pct"]-b[i]["accuracy_pct"]) for i in a]
    loss_gap = [abs(a[i]["loss"]-b[i]["loss"]) for i in a]
    comparison = dict(seed=KEY[0], **paired(before, after),
                      saved_pct=100*(1-after["seconds"]/before["seconds"]),
                      original_final_pct=before["final_pct"], optimized_final_pct=after["final_pct"],
                      **{"delta_"+k: after[k]-before[k] for k in
                         ("final_pct", "acquired_pct", "gain_pp", "forgetting_pp", "bwt_pp", "old_ce")},
                      changed_lengths=sum(old[t]["epochs"] != new[t]["epochs"] for t in old),
                      changed_selections=sum(old[t]["selection"] != new[t]["selection"] for t in old),
                      changed_accuracy_points=sum(d > 1e-10 for d in gap), max_accuracy_gap_pp=max(gap),
                      max_test_loss_gap=max(loss_gap), shared_steps=len(shared),
                      steps_only_original=len(u)-len(shared), steps_only_optimized=len(v)-len(shared),
                      changed_decisions=len(decisions),
                      **{"max_abs_"+k: val for k, val in drifts.items()})
    write("comparison", [comparison])
    print("Verified 2 runs, 20 stages,", len(a)+len(b), "evaluation points and", len(u)+len(v), "updates")
    for k, val in comparison.items():
        print(k, val)


if __name__ == "__main__":
    main()
