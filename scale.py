"""Experiment 04: shared linear predictor on ten permuted tasks."""
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from run import paired, write_csv, write_json
import numpy as np
from sklearn.model_selection import train_test_split

from theo_cl.data import load_images
from theo_cl.matrix import train_path

ROOT = Path(__file__).resolve().parent


def prepare(images, labels, seed, cfg):
    rng = np.random.default_rng(seed)
    rows, _ = train_test_split(np.arange(len(images)), test_size=cfg["validation"],
                               stratify=labels, random_state=seed)
    X = images[rows].astype(np.float64)/255.
    Y = np.eye(10)[labels[rows]]
    d = X.shape[1]
    # Permuting the current input columns permutes both sufficient statistics.
    # Compute them once rather than reloading identical images for every task.
    F = X.T @ X / len(X) + cfg["options"]["ridge"] * np.eye(d)
    z = X.T @ Y / len(X)
    count = cfg["options"]["count"]
    perms = [np.arange(d)] + [rng.permutation(d) for _ in range(count-1)]
    selected = [rng.choice(len(X), cfg["basis_samples"], replace=False) for _ in perms]
    return F, z, perms, [X[idx][:, p] for idx, p in zip(selected, perms)]


def stream(F, z, perms, samples, method):
    for p, sample in zip(perms, samples):
        yield F[np.ix_(p, p)], z[p], sample if method == "gpm" else None


def evaluate(path, diagnostics, F, z, perms, test, labels, budget, method):
    n = len(perms)
    if len(path) != n+1 or len(diagnostics) != n:
        raise ArithmeticError("incomplete trajectory")
    acc = np.full((n, n), np.nan)
    old = np.zeros(n)
    pre = np.zeros(n)
    records = []
    for j, p in enumerate(perms):
        # X[:, p] @ W == X @ W[argsort(p)]. Score pre/post models in one GEMM.
        inv = np.argsort(p)
        all_W = np.column_stack([W[inv] for W in path[j:]])
        scores = (test @ all_W).reshape(len(test), n-j+1, 10)
        accuracy = 100 * np.mean(scores.argmax(axis=2) == labels[:, None], axis=0)
        pre[j], acc[j:, j] = accuracy[0], accuracy[1:]
        grad = np.sum(all_W * (F @ all_W - 2*np.tile(z, (1, n-j+1))), axis=0)
        losses = grad.reshape(-1, 10).sum(axis=1) + 1.
        delta = losses[1:] - losses[1]
        old[j:] += delta
        for i in range(j, n):
            records.append(dict(after=i+1, task=j+1, accuracy_pct=acc[i, j],
                                pre_pct=pre[j], train_loss=losses[i-j+1], delta=delta[i-j]))
    for i, r in enumerate(diagnostics):
        limit = i*budget
        r.update(old_delta_sum=old[i], reference=limit, acquisition_pct=acc[i, i],
                 gain_pp=acc[i, i]-pre[i])
        if r["proxy"] is not None:
            if not old[i] <= r["proxy"]+1e-8 or not r["proxy"] <= limit+1e-8:
                raise ArithmeticError("historical upper bound violation")
            if method == "full" and not abs(old[i]-r["proxy"]) <= 1e-8:
                raise ArithmeticError("loss recurrence is not exact")
    metrics = dict(final_pct=acc[-1].mean(), old_pct=acc[-1, :-1].mean(),
                   new_pct=acc[-1, -1], acquired_pct=acc.diagonal().mean(),
                   gain_pp=np.mean(acc.diagonal()-pre),
                   forgetting_pp=np.mean(np.nanmax(acc[:-1, :-1], axis=0)-acc[-1, :-1]),
                   bwt_pp=np.mean(acc[-1, :-1]-acc.diagonal()[:-1]),
                   old_loss_delta=old[-1]/(n-1), over_final=int(old[-1]>(n-1)*budget+1e-8))
    if not np.all(np.isfinite(list(metrics.values()))):
        raise ArithmeticError("nonfinite metric")
    return metrics, records


def summarize(rows, cfg):
    table = {m: {r["seed"]: r for r in rows if r["method"] == m} for m in cfg["methods"]}
    keys = [k for k in rows[0] if k not in ("seed", "method")]
    values = {m: {k: [res[s][k] for s in cfg["seeds"]] for k in keys}
              for m, res in table.items()}
    means = {m: {k: float(np.mean(x)) for k, x in v.items()} for m, v in values.items()}
    diff = {m: {k: paired(v[k], values["gpm"][k]) for k in keys
                if k not in ("seconds", "over_final")} for m, v in values.items() if m != "gpm"}
    return dict(means=means, minus_gpm=diff, n=len(cfg["seeds"]))


def main():
    cfg = json.loads((ROOT/"configs/04.json").read_text())
    out = ROOT/"outputs/04"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    out.mkdir(parents=True, exist_ok=False)
    write_json(out/"run.json", cfg)
    print("output", out.relative_to(ROOT))
    X, y, test, labels = load_images()
    test = test.astype(np.float64)/255.
    rows, stages, records = [], [], []
    for seed in cfg["seeds"]:
        F, z, perms, samples = prepare(X, y, seed, cfg)
        first = None
        for method in cfg["methods"]:
            start = perf_counter()
            path, diagnostics = train_path(stream(F, z, perms, samples, method),
                                           method, **cfg["options"])
            elapsed = perf_counter() - start
            if first is None:
                first = path[1]
            np.testing.assert_allclose(first, path[1], atol=1e-10, rtol=0)
            metrics, trajectory = evaluate(path, diagnostics, F, z, perms, test, labels,
                                           cfg["options"]["budget"], method)
            rows.append(dict(seed=seed, method=method, **metrics, seconds=elapsed))
            stages.extend(dict(seed=seed, method=method, **r) for r in diagnostics)
            records.extend(dict(seed=seed, method=method, **r) for r in trajectory)
            print(seed, method, round(metrics["final_pct"], 3), round(elapsed, 2), flush=True)
    write_csv(out/"seeds.csv", rows)
    write_csv(out/"stages.csv", stages)
    write_csv(out/"trajectory.csv", records)
    write_json(out/"summary.json", summarize(rows, cfg))


if __name__ == "__main__":
    main()
