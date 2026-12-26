"""Compact, strongly regularized PyTorch Survival models (DeepSurv + Discrete-Time Hazard)."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _cox_loss_torch(eta: torch.Tensor, times: torch.Tensor, events: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(times, descending=True)
    eta_s = eta[order]
    ev_s = events[order]
    # Breslow partial likelihood (full-batch on ~900 patients is tiny and exact!)
    shift = eta_s.max().detach()
    w = torch.exp(torch.clamp(eta_s - shift, -25.0, 25.0))
    log_cum = torch.log(torch.clamp(torch.cumsum(w, dim=0), min=1e-12))
    loss = -(ev_s * (eta_s - shift - log_cum)).sum() / torch.clamp(ev_s.sum(), min=1.0)
    return loss


class _MLP(nn.Module):
    def __init__(self, in_dim: int, hidden: tuple[int, ...], out_dim: int, dropout: float) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden:
            layers.extend([
                nn.Linear(prev, h),
                nn.LayerNorm(h),
                nn.SiLU(),
                nn.Dropout(dropout),
            ])
            prev = h
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DeepSurvMLP:
    """Multi-seed regularized PyTorch Cox MLP (higher predict() = higher risk)."""

    def __init__(
        self,
        hidden: tuple[int, ...] = (64, 32),
        dropout: float = 0.4,
        lr: float = 3e-3,
        weight_decay: float = 5e-2,
        epochs: int = 200,
        patience: int = 30,
        seeds: tuple[int, ...] = (42, 43, 44),
    ) -> None:
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.patience = patience
        self.seeds = seeds
        self.models_: list[nn.Module] = []

    def fit(
        self,
        X_tr: np.ndarray,
        t_tr: np.ndarray,
        e_tr: np.ndarray,
        X_va: np.ndarray | None = None,
        t_va: np.ndarray | None = None,
        e_va: np.ndarray | None = None,
    ) -> "DeepSurvMLP":
        self.models_ = []
        device = torch.device("cpu")  # ~900 rows: CPU is faster & deterministic!
        xtr = torch.tensor(X_tr, dtype=torch.float32, device=device)
        ttr = torch.tensor(t_tr, dtype=torch.float32, device=device)
        etr = torch.tensor(e_tr, dtype=torch.float32, device=device)
        use_val = X_va is not None and t_va is not None and e_va is not None
        if use_val:
            xva = torch.tensor(X_va, dtype=torch.float32, device=device)
            tva = torch.tensor(t_va, dtype=torch.float32, device=device)
            eva = torch.tensor(e_va, dtype=torch.float32, device=device)

        for seed in self.seeds:
            _set_seed(seed)
            model = _MLP(X_tr.shape[1], self.hidden, 1, self.dropout).to(device)
            opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

            best_val = float("inf")
            best_state = None
            wait = 0
            for _ in range(self.epochs):
                model.train()
                opt.zero_grad()
                eta = model(xtr).squeeze(-1)
                loss = _cox_loss_torch(eta, ttr, etr)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

                if use_val:
                    model.eval()
                    with torch.no_grad():
                        vloss = float(_cox_loss_torch(model(xva).squeeze(-1), tva, eva).item())
                    if vloss < best_val - 1e-5:
                        best_val = vloss
                        best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                        wait = 0
                    else:
                        wait += 1
                        if wait >= self.patience:
                            break
            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            self.models_.append(model)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        x = torch.tensor(X, dtype=torch.float32)
        preds = []
        with torch.no_grad():
            for m in self.models_:
                preds.append(m(x).squeeze(-1).numpy().astype(np.float64))
        return np.mean(preds, axis=0)


class DiscreteHazardMLP:
    """Non-PH Discrete-Time Logistic-Hazard Neural Net (returns -RMST risk score)."""

    def __init__(
        self,
        n_bins: int = 12,
        hidden: tuple[int, ...] = (64, 32),
        dropout: float = 0.4,
        lr: float = 3e-3,
        weight_decay: float = 5e-2,
        smooth_l2: float = 0.05,
        epochs: int = 200,
        patience: int = 30,
        seeds: tuple[int, ...] = (42, 43, 44),
    ) -> None:
        self.n_bins = n_bins
        self.hidden = hidden
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.smooth_l2 = smooth_l2
        self.epochs = epochs
        self.patience = patience
        self.seeds = seeds
        self.edges_: np.ndarray | None = None
        self.dt_: np.ndarray | None = None
        self.models_: list[nn.Module] = []

    def _targets(self, t: np.ndarray, e: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        assert self.edges_ is not None
        k = len(self.edges_) - 1
        n = len(t)
        bin_idx = np.clip(np.searchsorted(self.edges_[1:], t, side="left"), 0, k - 1)
        mask = np.zeros((n, k), dtype=np.float32)
        y = np.zeros((n, k), dtype=np.float32)
        for i in range(n):
            b = int(bin_idx[i])
            mask[i, : b + 1] = 1.0
            if e[i] == 1:
                y[i, b] = 1.0
        return torch.tensor(y), torch.tensor(mask)

    def fit(
        self,
        X_tr: np.ndarray,
        t_tr: np.ndarray,
        e_tr: np.ndarray,
        X_va: np.ndarray | None = None,
        t_va: np.ndarray | None = None,
        e_va: np.ndarray | None = None,
    ) -> "DiscreteHazardMLP":
        ev_times = t_tr[e_tr == 1]
        edges = np.unique(np.quantile(ev_times, np.linspace(0.0, 1.0, self.n_bins + 1)))
        edges[0] = min(float(t_tr.min()), float(edges[0])) - 1e-3
        edges[-1] = max(float(t_tr.max()), float(edges[-1]))
        self.edges_ = edges
        self.dt_ = np.diff(edges)
        k = len(edges) - 1

        xtr = torch.tensor(X_tr, dtype=torch.float32)
        ytr, mtr = self._targets(t_tr, e_tr)
        use_val = X_va is not None and t_va is not None and e_va is not None
        if use_val:
            xva = torch.tensor(X_va, dtype=torch.float32)
            yva, mva = self._targets(t_va, e_va)

        bce = nn.functional.binary_cross_entropy_with_logits
        self.models_ = []
        for seed in self.seeds:
            _set_seed(seed)
            model = _MLP(X_tr.shape[1], self.hidden, k, self.dropout)
            opt = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=self.epochs)

            best_val = float("inf")
            best_state = None
            wait = 0
            for _ in range(self.epochs):
                model.train()
                opt.zero_grad()
                logits = model(xtr)
                loss_mat = bce(logits, ytr, reduction="none") * mtr
                smooth = ((logits[:, 1:] - logits[:, :-1]) ** 2).mean() if k > 1 else 0.0
                loss = loss_mat.sum() / torch.clamp(mtr.sum(), min=1.0) + self.smooth_l2 * smooth
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                sched.step()

                if use_val:
                    model.eval()
                    with torch.no_grad():
                        vl = bce(model(xva), yva, reduction="none") * mva
                        vloss = float((vl.sum() / torch.clamp(mva.sum(), min=1.0)).item())
                    if vloss < best_val - 1e-5:
                        best_val = vloss
                        best_state = {key: val.detach().clone() for key, val in model.state_dict().items()}
                        wait = 0
                    else:
                        wait += 1
                        if wait >= self.patience:
                            break
            if best_state is not None:
                model.load_state_dict(best_state)
            model.eval()
            self.models_.append(model)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.dt_ is not None
        x = torch.tensor(X, dtype=torch.float32)
        risks = []
        with torch.no_grad():
            for m in self.models_:
                h = torch.sigmoid(m(x)).numpy().astype(np.float64)
                surv = np.cumprod(1.0 - np.clip(h, 0.0, 1.0 - 1e-7), axis=1)
                rmst = surv @ self.dt_
                risks.append(-rmst)
        return np.mean(risks, axis=0)
