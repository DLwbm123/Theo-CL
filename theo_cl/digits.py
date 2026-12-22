"""Frozen shared-readout Digits benchmark. Test examples live in the evaluator."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from sklearn.model_selection import train_test_split

from .compression import compress, modes
from .geometry import progress, trust_minimize
from .online import History


@dataclass(frozen=True)
class Task:
    negative: int
    positive: int
    F: np.ndarray
    target: np.ndarray
    X_test: np.ndarray
    positive_test: np.ndarray

    def loss(self, theta):
        return float(theta @ self.F @ theta - 2 * self.target @ theta + 1)

    def accuracy(self, theta):
        return float(100 * np.mean((self.X_test @ theta > 0) == self.positive_test))


def make_tasks(X, labels, seed, *, pixel_divisor, ridge, test_fraction):
    """Split once per seed. Pair order determines the binary label mapping."""
    if ridge <= 0 or pixel_divisor <= 0:
        raise ValueError("ridge and pixel divisor must be positive")
    X = X.astype(float) / pixel_divisor
    tasks = []
    for neg, pos in np.random.default_rng(seed).permutation(10).reshape(5, 2):
        idx = np.flatnonzero((labels == pos) | (labels == neg))
        train, test = train_test_split(idx, test_size=test_fraction,
                                       stratify=labels[idx], random_state=seed)
        T = X[train]
        y = np.where(labels[train] == pos, 1., -1.)
        F = T.T @ T / len(y) + ridge * np.eye(T.shape[1])
        tasks.append(Task(int(neg), int(pos), F, T.T @ y / len(y),
                          X[test], labels[test] == pos))
    return tasks


def train(tasks, policy):
    """Only the current state and current training objective enter fit."""
    current = History.start(len(tasks[0].target), policy)
    trace = [current]  # Recorded for retrospective scoring only.
    start = perf_counter()
    for i, task in enumerate(tasks, 1):
        current = current.fit(task.F, task.target, final=i == len(tasks))
        trace.append(current)
    return trace, perf_counter() - start


def score_path(tasks, parameters):
    """Common offline metrics. The first vector is the pre-training state."""
    n = len(tasks)
    if len(parameters) != n + 1:
        raise ValueError("expected an initial vector and one vector per task")
    acc = np.full((n, n), np.nan)
    bases = [task.loss(theta) for task, theta in zip(tasks, parameters[1:])]
    before = [task.accuracy(theta) for task, theta in zip(tasks, parameters)]
    drops = [task.loss(theta) - base
             for task, theta, base in zip(tasks, parameters, bases)]
    records = []
    for t, theta in enumerate(parameters[1:], 1):
        losses = [task.loss(theta) for task in tasks[:t]]
        old = sum(losses[j] - bases[j] for j in range(t-1))
        for j, task in enumerate(tasks[:t]):
            acc[t-1, j] = task.accuracy(theta)
            records.append(dict(
                after=t, task=j+1, negative=task.negative, positive=task.positive,
                accuracy_pct=acc[t-1, j], before_learning_pct=before[j],
                train_loss=losses[j], train_delta=losses[j] - bases[j],
                acquisition_drop=drops[j], old_delta_sum=old,
            ))
    # Exclude the final task from forgetting, and exclude the final row
    # from the historical maximum. Improvements can give negative forgetting.
    forgetting = np.nanmax(acc[:-1, :-1], axis=0) - acc[-1, :-1]
    summary = dict(
        old_acc_pct=np.mean(acc[-1, :-1]), new_acc_pct=acc[-1, -1],
        mean_acc_pct=np.mean(acc[-1]), old_loss_delta=old/(n-1), new_loss=bases[-1],
        acquisition_pct=np.mean(acc.diagonal()),
        acquisition_gain_pp=np.mean(acc.diagonal() - before),
        forgetting_pp=np.mean(forgetting), mean_train_drop=np.mean(drops),
    )
    return summary, records


def evaluate(tasks, trace):
    """Enforce the hard guarantees only for the constrained learners."""
    summary, records = score_path(tasks, [state.theta for state in trace])
    for row in records:
        t = row["after"]
        state = trace[t]
        limit = (t-1) * state.policy.budget
        if row["task"] == t:
            old = row["old_delta_sum"]
            if not old <= state.c + 1e-8 or not state.c <= limit + 1e-8:
                raise ArithmeticError(f"task {t}: actual={old}, proxy={state.c}, limit={limit}")
            if not row["acquisition_drop"] >= -1e-8:
                raise ArithmeticError("current loss increased despite a feasible zero step")
        row.update(proxy=state.c, limit=limit, next_memory=state.choice,
                   curvature_bytes=state.memory.nbytes if state.memory else 0)
    summary["curvature_bytes"] = max(row["curvature_bytes"] for row in records)
    return summary, records


def audit_choices(tasks, trace):
    """After training, replay two hypothetical decisions at each *same* anchor.

    The local uncompressed H already incorporates earlier compression. The next
    training objective is available here for measurement only, never for selection.
    """
    for t in range(2, len(tasks)):
        prev, now = trace[t-1], trace[t]
        H = prev.memory.dense() + tasks[t-1].F
        b, R, r = now.b, now.slack, now.policy.rank
        w = np.linalg.solve(H, b)
        factors = modes(H, now.policy.split)
        s = factors[1]
        top = compress(H, factors, r).dense()
        fixed = compress(H, factors, r, w).dense()
        a, c = progress(H, top, b, R), progress(H, fixed, b, R)
        use_fix = now.choice == "repair"
        selected = c if use_fix else a
        if selected < max(a, c) - 1.1e-9:
            raise ArithmeticError("selected a smaller progress guarantee")
        task = tasks[t]
        g = task.F @ now.theta - task.target

        # Exact old objectives are confined to this evaluator. Their sum may
        # decrease, even when an individual old task is getting worse.
        bases = [task_i.loss(state_i.theta)
                 for task_i, state_i in zip(tasks[:t], trace[1:t+1])]

        def old_delta(theta):
            return sum(old.loss(theta) - base for old, base in zip(tasks[:t], bases))

        def outcome(M):
            step = trust_minimize(task.F, g, M, b, R)
            theta = now.theta + step
            old = old_delta(theta)
            proxy = now.c + 2 * b @ step + step @ M @ step
            if not old <= proxy + 1e-8 or not proxy <= now.c + R + 1e-8:
                raise ArithmeticError("candidate violates historical budget")
            return task.loss(now.theta) - task.loss(theta), old

        best, old_local = outcome(H)
        d_top, old_top = outcome(top)
        d_fixed, old_fixed = outcome(fixed)
        selected_drop = d_fixed if use_fix else d_top
        selected_old = old_fixed if use_fix else old_top
        actual = task.loss(now.theta) - task.loss(trace[t+1].theta)
        if (abs(actual - selected_drop) > 1e-8
                or abs(old_delta(trace[t+1].theta) - selected_old) > 1e-8):
            raise ArithmeticError("candidate and deployed step disagree")
        for rho, drop in ((a, d_top), (c, d_fixed)):
            if not rho * best - 1e-8 <= drop <= best + 1e-8:
                raise ArithmeticError("observed decrease violates the local progress bound")
        yield dict(after=t, slack=R, sigma_r=s[r-1] if r else None,
                   sigma_next=s[r] if r < len(s) else 0.,
                   chi=np.sqrt(R / (R + b @ w)), rho_top=a, rho_repair=c,
                   selected=now.choice, rho_selected=selected, delta_rho=selected-a,
                   drop_local=best, drop_top=d_top, drop_repair=d_fixed,
                   drop_selected=selected_drop, delta_drop=selected_drop-d_top,
                   old_before=old_delta(now.theta), old_limit=now.c+R, old_local=old_local,
                   old_top=old_top, old_repair=old_fixed, old_selected=selected_old,
                   delta_old=selected_old-old_top)
