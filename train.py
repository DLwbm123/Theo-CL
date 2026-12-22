"""Experiment 05. One common network and a single change in the output layer."""

from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from run import paired, write_csv, write_json
import numpy as np
from scipy.special import logsumexp
from sklearn.utils import shuffle

from theo_cl.data import load_images
from theo_cl.matrix import extend_basis
from theo_cl.network import HeadRegion, epoch, forward, head_statistics

ROOT = Path(__file__).resolve().parent


def get_data():
    X, y, T, test_y = load_images()

    def normalize(a):
        return (a.astype(np.float32)/255. - .1307) / .3081

    return normalize(X[6000:]), y[6000:], normalize(T), test_y


def permutations(seed):
    order = shuffle(np.arange(10), random_state=seed)
    return [shuffle(np.arange(784), random_state=int(r*100+i)) for i, r in enumerate(order)]


def inputs(X, p):
    return np.ascontiguousarray(X[:, p])


def initialize(seed):
    rng = np.random.default_rng(seed)
    return [rng.uniform(-n**-.5, n**-.5, (m, n)).astype(np.float32)
            for n, m in ((784, 100), (100, 100), (100, 10))]


def train(X, y, perms, seed, hybrid, folder):
    weights = initialize(seed)
    basis = [np.empty((W.shape[1], 0)) for W in weights]
    region = HeadRegion() if hybrid else None
    snapshots = [[W.copy() for W in weights]]
    stages = []
    for t, p in enumerate(perms):
        current = inputs(X, p)
        rng = np.random.default_rng([seed, t, 501])
        projectors = [(np.eye(len(U)) - U@U.T).astype(np.float32) if U.size else None
                      for U in basis]
        projected = None if t == 0 else current @ projectors[0]
        for _ in range(5):
            epoch(current, y, weights, projectors, projected, rng.permutation(len(y)),
                  region if t else None)
        if any(not np.isfinite(w).all() for w in weights):
            raise ArithmeticError("nonfinite network")
        snapshots.append([W.copy() for W in weights])
        proxy = None
        if t+1 < len(perms):
            examples = current[rng.choice(len(y), 300, replace=False)]
            h1, h2, _ = forward(examples, weights)
            for j in range(2 if hybrid else 3):
                sample = (examples, h1, h2)[j].astype(float)
                basis[j] = extend_basis(basis[j], sample, (.95, .99, .99)[j])
            if hybrid:
                stats = head_statistics(current, y, weights)
                if seed == 0 and t == 0:
                    # Local only, for the independent full-network product check.
                    np.savez(folder/"first.npz", *weights, stats[1])
                proxy = region.finish(weights[-1], stats)
        elif hybrid:
            proxy = region.finish(weights[-1])
        stages.append(dict(after=t+1, hidden1=basis[0].shape[1], hidden2=basis[1].shape[1],
                           readout=None if hybrid else basis[2].shape[1], proxy=proxy,
                           reference=t*.05))
        print("stage", t+1, "proxy", proxy, flush=True)
    return snapshots, stages


def assess(data, perms, snapshots, stages):
    X, y, T, test_y = data
    n = len(perms)
    accuracy = np.full((n, n), np.nan)
    loss = np.full((n, n), np.nan)
    pre = np.zeros(n)
    records = []
    for j, p in enumerate(perms):
        train_x, test_x = inputs(X, p), inputs(T, p)

        def score(model):
            logits = forward(test_x, model)[-1]
            return 100*np.mean(logits.argmax(axis=1) == test_y)

        pre[j] = score(snapshots[j])
        for i in range(j, n):
            W = snapshots[i+1]
            accuracy[i, j] = score(W)
            logits = forward(train_x, W)[-1].astype(float)
            loss[i, j] = (logsumexp(logits, axis=1) - logits[np.arange(len(y)), y]).mean()
            records.append(dict(after=i+1, task=j+1, accuracy_pct=accuracy[i, j],
                                train_loss=loss[i, j], pre_pct=pre[j],
                                delta=loss[i, j]-loss[j, j]))
    for t in range(n):
        old = np.sum(loss[t, :t] - loss.diagonal()[:t])
        stages[t].update(old_sum=old, acquired_pct=accuracy[t, t],
                         gain_pp=accuracy[t, t]-pre[t])
    summary = dict(final_pct=accuracy[-1].mean(), new_pct=accuracy[-1, -1],
                   old_pct=accuracy[-1, :-1].mean(), acquired_pct=accuracy.diagonal().mean(),
                   gain_pp=np.mean(accuracy.diagonal()-pre),
                   forgetting_pp=np.mean(np.nanmax(accuracy[:-1, :-1], axis=0)-accuracy[-1, :-1]),
                   bwt_pp=np.mean(accuracy[-1, :-1]-accuracy.diagonal()[:-1]),
                   old_loss_delta=stages[-1]["old_sum"]/(n-1),
                   over_steps=sum(s["old_sum"] > s["reference"]+1e-6 for s in stages))
    if not np.isfinite(list(summary.values())).all():
        raise ArithmeticError("nonfinite metrics")
    return summary, records


def main():
    path = ROOT/"outputs/05"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    path.mkdir(parents=True, exist_ok=False)
    print("Writing", path.relative_to(ROOT))
    data = get_data()
    results, stages, records = [], [], []
    methods = ("gpm", "hybrid")
    for seed in (0, 1, 2):
        perms = permutations(seed)
        for method in methods:
            start = perf_counter()
            snapshots, diag = train(*data[:2], perms, seed, method == "hybrid", path)
            elapsed = perf_counter()-start
            if method == "gpm":
                first = snapshots[1]
            for ref, new in zip(first, snapshots[1]):
                np.testing.assert_allclose(ref, new, rtol=0, atol=1e-7)
            metrics, trace = assess(data, perms, snapshots, diag)
            row = dict(seed=seed, method=method, **metrics, seconds=elapsed)
            results.append(row)
            print(row, flush=True)
            stages.extend(dict(seed=seed, method=method, **r) for r in diag)
            records.extend(dict(seed=seed, method=method, **r) for r in trace)
    write_csv(path/"seeds.csv", results)
    write_csv(path/"stages.csv", stages)
    write_csv(path/"trajectory.csv", records)
    groups = {m: {k: [r[k] for r in results if r["method"] == m]
                  for k in metrics} for m in methods}
    mean = {m: {k: float(np.mean(v)) for k, v in group.items()} for m, group in groups.items()}
    diff = {k: paired(groups["hybrid"][k], groups["gpm"][k]) for k in metrics}
    write_json(path/"summary.json", dict(means=mean, hybrid_minus_gpm=diff, n=3))


if __name__ == "__main__":
    main()
