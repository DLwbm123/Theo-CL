"""Online state. No dataset, prior task statistics or evaluation inputs."""

from dataclasses import dataclass

import numpy as np

from .compression import Blocks, Spectral, compress, global_upper, modes
from .geometry import progress, trust_minimize

METHODS = ("block", "global", "top", "repair", "choose", "full")


@dataclass(frozen=True)
class Policy:
    method: str
    split: int
    rank: int
    budget: float

    def validate(self, p):
        if self.method not in METHODS:
            raise ValueError(f"unknown method {self.method}")
        if not 0 < self.split < p or not 0 <= self.rank <= min(self.split, p-self.split):
            raise ValueError("invalid split or cross rank")
        if not np.isfinite(self.budget) or self.budget <= 0:
            raise ValueError("budget increment must be positive")

    def encode(self, H, b, slack):
        p, m, r = len(H), self.split, self.rank
        if self.method == "full":
            return Blocks.full(H), "full"
        if self.method == "global":
            slots = m*(m+1)//2 + (p-m)*(p-m+1)//2 + p*r
            return global_upper(H, slots), "global"

        factors = modes(H, m)
        if self.method == "block":
            return compress(H, factors, 0), "block"
        if self.method == "top" or not np.any(b) or r in (0, min(m, p-m)):
            return compress(H, factors, r), "top"
        aligned = compress(H, factors, r, np.linalg.solve(H, b))
        if self.method == "repair":
            return aligned, "repair"

        top = compress(H, factors, r)
        # Score both actual matrices. In particular, never assume that an
        # uncorrected rank-zero approximation satisfies the alignment condition.
        if progress(H, aligned.dense(), b, slack) > progress(H, top.dense(), b, slack) + 1e-9:
            return aligned, "repair"
        return top, "top"


@dataclass(frozen=True)
class History:
    """At theta, the stored proxy is c + 2 b.T x + x.T M x for cumulative x."""

    policy: Policy
    theta: np.ndarray
    b: np.ndarray
    c: float
    seen: int
    memory: Blocks | Spectral | None
    choice: str

    @classmethod
    def start(cls, dimension, policy):
        policy.validate(dimension)
        return cls(policy, np.zeros(dimension), np.zeros(dimension), 0., 0, None, "start")

    @property
    def slack(self):
        return self.seen * self.policy.budget - self.c

    def solve(self, F, g):
        """Solve in displacement coordinates at the fixed task start."""
        if not self.seen:
            np.linalg.cholesky(F)
            return -np.linalg.solve(F, g)
        if self.memory is None:
            raise ValueError("cannot resume from a terminal evaluation state")
        return trust_minimize(F, g, self.memory.dense(), self.b, self.slack)

    def append(self, u, F, h, *, final=False):
        """Recenter by u, then add new curvature F and HALF-gradient h at theta+u."""
        H, b, c = F, self.b + h, self.c
        if self.seen:
            if self.memory is None:
                raise ValueError("cannot resume from a terminal evaluation state")
            M = self.memory.dense()
            Mu = M @ u
            c += float(u @ Mu + 2 * self.b @ u)
            b = b + Mu
            H = M + F
            if not np.isfinite(c) or c > self.seen * self.policy.budget + 1e-8:
                raise ArithmeticError("old proxy exceeds its budget")
        slack = (self.seen + 1) * self.policy.budget - c
        memory, choice = (None, "end") if final else self.policy.encode(H, b, slack)
        return History(self.policy, self.theta + u, b, c, self.seen + 1, memory, choice)

    def fit(self, F, target, *, final=False):
        """Fit theta' F theta - 2 target' theta + const for one task."""
        u = self.solve(F, F @ self.theta - target)
        # The first task is at its exact unconstrained minimum by construction.
        h = F @ (self.theta + u) - target if self.seen else np.zeros_like(target)
        return self.append(u, F, h, final=final)
