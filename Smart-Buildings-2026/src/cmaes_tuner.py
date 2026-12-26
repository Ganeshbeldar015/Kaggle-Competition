"""Minimal pure-NumPy CMA-ES tuner for optimizing interpretable controller constants on OOD-Tune."""

from __future__ import annotations

import json
import math
import pathlib
from typing import Any, Callable

import numpy as np


class SimpleCMAES:
    """Standard diagonal/full CMA-ES (Hansen 2016) over normalized [0, 1]^d box."""

    def __init__(
        self,
        bounds: list[tuple[float, float]],
        x0: list[float] | None = None,
        sigma0: float = 0.22,
        popsize: int | None = None,
        seed: int = 42,
    ):
        self.lo = np.array([b[0] for b in bounds], dtype=np.float64)
        self.hi = np.array([b[1] for b in bounds], dtype=np.float64)
        self.n = self.lo.size
        self.rng = np.random.default_rng(seed)
        self.mean = (
            np.clip((np.asarray(x0, dtype=np.float64) - self.lo) / np.maximum(self.hi - self.lo, 1e-12), 0.0, 1.0)
            if x0 is not None
            else np.full(self.n, 0.5, dtype=np.float64)
        )
        self.sigma = float(sigma0)
        self.lam = popsize or (4 + int(3 * math.log(max(2, self.n))))
        self.mu = max(1, self.lam // 2)
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.weights = w / np.sum(w)
        self.mueff = float(1.0 / np.sum(self.weights**2))
        n = self.n
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2.0 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1.0 - self.c1, 2.0 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1.0 + 2.0 * max(0.0, math.sqrt((self.mueff - 1) / (n + 1)) - 1.0) + self.cs
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.C = np.eye(n)
        self.chiN = math.sqrt(n) * (1.0 - 1.0 / (4 * n) + 1.0 / (21 * n * n))
        self.gen = 0
        self.best_x: np.ndarray | None = None
        self.best_f = float("inf")

    def _decode(self, u: np.ndarray) -> np.ndarray:
        return self.lo + np.clip(u, 0.0, 1.0) * (self.hi - self.lo)

    def ask(self) -> tuple[list[np.ndarray], np.ndarray]:
        evals, evecs = np.linalg.eigh(self.C)
        evals = np.maximum(evals, 1e-12)
        B = evecs * np.sqrt(evals)
        z = self.rng.standard_normal((self.lam, self.n))
        u = self.mean[None, :] + self.sigma * (z @ B.T)
        u_clip = np.clip(u, 0.0, 1.0)
        return [self._decode(row) for row in u_clip], u_clip

    def tell(self, u_samples: np.ndarray, fitness: list[float] | np.ndarray) -> None:
        f = np.asarray(fitness, dtype=np.float64)
        order = np.argsort(f)
        if float(f[order[0]]) < self.best_f:
            self.best_f = float(f[order[0]])
            self.best_x = self._decode(u_samples[order[0]])
        old_mean = self.mean.copy()
        self.mean = self.weights @ u_samples[order[: self.mu]]
        y = (self.mean - old_mean) / max(self.sigma, 1e-12)
        evals, evecs = np.linalg.eigh(self.C)
        evals = np.maximum(evals, 1e-12)
        invsqrtC = (evecs / np.sqrt(evals)) @ evecs.T
        self.ps = (1.0 - self.cs) * self.ps + math.sqrt(self.cs * (2.0 - self.cs) * self.mueff) * (invsqrtC @ y)
        ps_norm = float(np.linalg.norm(self.ps))
        hsig = float(ps_norm / math.sqrt(1.0 - (1.0 - self.cs) ** (2 * (self.gen + 1))) < (1.4 + 2.0 / (self.n + 1)) * self.chiN)
        self.pc = (1.0 - self.cc) * self.pc + hsig * math.sqrt(self.cc * (2.0 - self.cc) * self.mueff) * y
        artmp = (u_samples[order[: self.mu]] - old_mean[None, :]) / max(self.sigma, 1e-12)
        self.C = (
            (1.0 - self.c1 - self.cmu) * self.C
            + self.c1 * (np.outer(self.pc, self.pc) + (1.0 - hsig) * self.cc * (2.0 - self.cc) * self.C)
            + self.cmu * (artmp.T * self.weights) @ artmp
        )
        self.C = 0.5 * (self.C + self.C.T)
        self.sigma *= math.exp((self.cs / self.damps) * (ps_norm / self.chiN - 1.0))
        self.sigma = float(np.clip(self.sigma, 0.01, 0.6))
        self.gen += 1


def run_cmaes(
    param_spec: list[tuple[str, float, float, float]],
    eval_fn: Callable[[dict[str, float]], float],
    generations: int = 8,
    popsize: int | None = None,
    seed: int = 42,
    checkpoint_path: pathlib.Path | None = None,
) -> dict[str, Any]:
    """param_spec: [(name, lo, hi, init), ...]. Minimizes eval_fn(params_dict)."""
    names = [p[0] for p in param_spec]
    bounds = [(p[1], p[2]) for p in param_spec]
    x0 = [p[3] for p in param_spec]
    opt = SimpleCMAES(bounds, x0=x0, popsize=popsize, seed=seed)
    history = []
    for _ in range(generations):
        cands, u_mat = opt.ask()
        fits = [float(eval_fn(dict(zip(names, c.tolist())))) for c in cands]
        opt.tell(u_mat, fits)
        row = {
            "gen": opt.gen,
            "best_f": opt.best_f,
            "gen_best": float(min(fits)),
            "sigma": opt.sigma,
            "best_params": dict(zip(names, opt.best_x.tolist())) if opt.best_x is not None else {},
        }
        history.append(row)
        if checkpoint_path is not None:
            checkpoint_path.write_text(json.dumps({"history": history, "best": row}, indent=2), encoding="utf-8")
    return {"best_f": opt.best_f, "best_params": dict(zip(names, opt.best_x.tolist())), "history": history}
