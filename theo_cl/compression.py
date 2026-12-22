"""Persistent curvature payloads. Materialize dense matrices only for small solves."""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular


def _pack(A):
    return A[np.tril_indices(len(A))]


def _unpack(packed, n):
    i, j = np.tril_indices(n)
    A = np.empty((n, n), dtype=packed.dtype)
    A[i, j] = A[j, i] = packed
    return A


@dataclass(frozen=True)
class Blocks:
    """Packed diagonal blocks and cross block X @ Y.T."""

    A: np.ndarray
    D: np.ndarray
    X: np.ndarray
    Y: np.ndarray

    @classmethod
    def full(cls, H):
        return cls(_pack(H), np.empty(0), np.empty((len(H), 0)), np.empty((0, 0)))

    @property
    def nbytes(self):
        return self.A.nbytes + self.D.nbytes + self.X.nbytes + self.Y.nbytes

    def dense(self):
        A = _unpack(self.A, len(self.X))
        if len(self.Y) == 0:
            return A
        D = _unpack(self.D, len(self.Y))
        C = self.X @ self.Y.T
        return np.block([[A, C], [C.T, D]])


@dataclass(frozen=True)
class Spectral:
    """Global low-rank control with a scalar spectral upper bound on the tail."""

    floor: np.float64
    vectors: np.ndarray
    excess: np.ndarray

    @property
    def nbytes(self):
        return self.floor.nbytes + self.vectors.nbytes + self.excess.nbytes

    def dense(self):
        V = self.vectors
        return self.floor * np.eye(len(V)) + (V * self.excess) @ V.T


def global_upper(H, slots):
    """Use the largest global rank that fits the given number of float64 slots."""
    p = len(H)
    if slots < 1:
        raise ValueError("need at least one scalar for the spectral floor")
    rank = min(p - 1, (slots - 1) // (p + 1))
    values, vectors = np.linalg.eigh(H)
    floor = values[p - rank - 1]
    return Spectral(floor, vectors[:, p-rank:].copy(), values[p-rank:] - floor)


def modes(H, split):
    """Whiten the cross block and return X, sigma, Y with H12 = X @ Y.T."""
    if not 0 < split < len(H):
        raise ValueError("both blocks must be nonempty")
    L = np.linalg.cholesky(H[:split, :split])
    R = np.linalg.cholesky(H[split:, split:])
    K = solve_triangular(L, H[:split, split:], lower=True)
    K = solve_triangular(R, K.T, lower=True).T
    U, sigma, Vt = np.linalg.svd(K, full_matrices=False)
    if sigma[0] >= 1:
        raise ValueError("H must be positive definite and well-conditioned")
    return (L @ U) * np.sqrt(sigma), sigma, (R @ Vt.T) * np.sqrt(sigma)


def compress(H, factors, rank, center=None):
    """Reserve one of rank slots for center matching when center=H^{-1} b.

    Before correction the residual M-H is Z @ Z.T. Removing the direction
    Z.T @ center in factor space preserves PSD and annihilates the residual
    on center. The sign on the second block is crucial.
    """
    X, sigma, Y = factors
    if not 0 <= rank <= len(sigma):
        raise ValueError("cross rank exceeds block dimensions")
    split = len(X)
    align = center is not None and np.any(center) and 0 < rank < len(sigma)
    k = rank - int(align)
    # Slices must own their storage, or even rank zero retains the full SVD.
    left, right = X[:, :k].copy(), Y[:, :k].copy()
    Z = np.vstack((X[:, k:], -Y[:, k:]))
    if align:
        a = Z.T @ center
        if np.linalg.norm(a) <= 5e-14 * np.linalg.norm(Z) * np.linalg.norm(center):
            # Already aligned. Spend the spare slot on the largest remaining mode.
            a = np.zeros_like(a)
            a[0] = 1.0
        else:
            a /= np.linalg.norm(a)
        t = Z @ a
        left = np.column_stack((left, t[:split]))
        right = np.column_stack((right, -t[split:]))
        Z -= np.outer(t, a)
    A = H[:split, :split] + Z[:split] @ Z[:split].T
    D = H[split:, split:] + Z[split:] @ Z[split:].T
    return Blocks(_pack(A), _pack(D), left, right)
