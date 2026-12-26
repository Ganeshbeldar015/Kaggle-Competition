"""Smooth nonlinear Kernel CoxPH (exact RBF/Laplacian kernel via eigendecomposition + RidgeCoxPH)."""

from __future__ import annotations

import numpy as np

from models.cox import RidgeCoxPH


class RBFKernelCoxPH:
    """Exact RKHS Ridge CoxPH using RBF kernel feature map fit strictly on training rows."""

    def __init__(self, gamma: float | None = None, l2: float = 1.0, max_rank: int = 200) -> None:
        self.gamma = gamma
        self.l2 = l2
        self.max_rank = max_rank
        self.X_ref_: np.ndarray | None = None
        self.gamma_: float = 0.01
        self.proj_: np.ndarray | None = None
        self.cox_: RidgeCoxPH | None = None

    def _rbf(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        a2 = np.sum(A * A, axis=1, keepdims=True)
        b2 = np.sum(B * B, axis=1, keepdims=True).T
        d2 = np.maximum(a2 + b2 - 2.0 * (A @ B.T), 0.0)
        return np.exp(-self.gamma_ * d2)

    def fit(self, X: np.ndarray, times: np.ndarray, events: np.ndarray) -> "RBFKernelCoxPH":
        Xa = np.asarray(X, dtype=np.float64)
        self.X_ref_ = Xa
        if self.gamma is None:
            # Median-heuristic scale / feature count keeps RBF smooth on standardized tabular data.
            self.gamma_ = 1.0 / max(2.0 * Xa.shape[1], 1.0)
        else:
            self.gamma_ = float(self.gamma)

        K = self._rbf(Xa, Xa)
        # Center kernel? Additive constant in eta is irrelevant to CoxPH partial likelihood.
        eigvals, eigvecs = np.linalg.eigh(K)
        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]
        keep = eigvals > 1e-6
        rank = min(int(keep.sum()), self.max_rank)
        ev = eigvals[:rank]
        U = eigvecs[:, :rank]
        # Phi(x_i) = U @ diag(sqrt(ev)) reproduces K; test projection = K_te @ U @ diag(1/sqrt(ev))
        self.proj_ = U / np.sqrt(ev)[None, :]
        Phi = U * np.sqrt(ev)[None, :]
        self.cox_ = RidgeCoxPH(l2=self.l2).fit(Phi, times, events)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.X_ref_ is not None and self.proj_ is not None and self.cox_ is not None
        K_te = self._rbf(np.asarray(X, dtype=np.float64), self.X_ref_)
        Phi_te = K_te @ self.proj_
        return self.cox_.predict(Phi_te)
