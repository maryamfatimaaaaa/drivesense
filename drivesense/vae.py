"""Generative anomaly model: a small tabular VAE trained only on NORMAL windows.

Reconstruction error of a window = how far it is from the learned distribution of
normal (Pakistani) driving. It does not use the risk labels except to select
which windows count as "normal" for training.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from sklearn.preprocessing import StandardScaler

from . import config as C


class TabularVAE(nn.Module):
    def __init__(self, d_in, hidden=(64, 32), latent=8):
        super().__init__()
        h1, h2 = hidden
        self.enc = nn.Sequential(nn.Linear(d_in, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU())
        self.mu = nn.Linear(h2, latent)
        self.logvar = nn.Linear(h2, latent)
        self.dec = nn.Sequential(nn.Linear(latent, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(), nn.Linear(h1, d_in))

    def forward(self, x):
        h = self.enc(x)
        mu, logvar = self.mu(h), self.logvar(h).clamp(-8, 8)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar) if self.training else mu
        return self.dec(z), mu, logvar


class VAEAnomalyScorer:
    """fit(X_normal) -> score(X) in [0,1] (empirical CDF of held-out normal errors)."""

    def __init__(self, params=None, seed=C.SEED):
        self.p = dict(C.VAE_PARAMS, **(params or {}))
        self.seed = seed
        self.history = []

    def fit(self, X_normal: np.ndarray):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        self.scaler = StandardScaler().fit(X_normal)
        Xs = self.scaler.transform(X_normal).astype(np.float32)
        Xs = np.nan_to_num(np.clip(Xs, -10, 10))
        idx = rng.permutation(len(Xs))
        n_val = max(16, int(self.p["val_frac"] * len(Xs)))
        Xv, Xt = torch.tensor(Xs[idx[:n_val]]), torch.tensor(Xs[idx[n_val:]])
        self.model = TabularVAE(Xs.shape[1], self.p["hidden"], self.p["latent"])
        opt = torch.optim.Adam(self.model.parameters(), lr=self.p["lr"], weight_decay=self.p["weight_decay"])
        best, best_state, bad = np.inf, None, 0
        bs = self.p["batch_size"]
        for ep in range(self.p["max_epochs"]):
            self.model.train()
            beta = self.p["beta"] * min(1.0, (ep + 1) / self.p["kl_warmup_epochs"])
            perm = torch.randperm(len(Xt))
            for i in range(0, len(Xt), bs):
                xb = Xt[perm[i:i + bs]]
                rec, mu, lv = self.model(xb)
                rec_loss = ((rec - xb) ** 2).sum(1).mean()
                kl = (-0.5 * (1 + lv - mu ** 2 - lv.exp()).sum(1)).mean()
                loss = rec_loss + beta * kl
                opt.zero_grad()
                loss.backward()
                opt.step()
            self.model.eval()
            with torch.no_grad():
                rv, mv, lvv = self.model(Xv)
                v_rec = ((rv - Xv) ** 2).sum(1).mean().item()
                v_kl = (-0.5 * (1 + lvv - mv ** 2 - lvv.exp()).sum(1)).mean().item()
            self.history.append(dict(epoch=ep, val_rec=v_rec, val_kl=v_kl))
            if ep >= self.p["kl_warmup_epochs"]:
                if v_rec + v_kl < best - 1e-4:
                    best, bad = v_rec + v_kl, 0
                    best_state = {k: t.clone() for k, t in self.model.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.p["patience"]:
                        break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.epochs_trained = len(self.history)
        self.ref_errors = np.sort(self._errors(Xv.numpy(), scaled=True))
        return self

    def _errors(self, X, scaled=False, per_feature=False):
        Xs = X if scaled else np.nan_to_num(np.clip(self.scaler.transform(X), -10, 10))
        self.model.eval()
        with torch.no_grad():
            rec, _, _ = self.model(torch.tensor(Xs, dtype=torch.float32))
        err = (rec.numpy() - Xs) ** 2
        return err if per_feature else err.mean(1)

    def raw_error(self, X):
        return self._errors(np.asarray(X, dtype=np.float64))

    def score(self, X):
        """Anomaly score in [0,1]: fraction of held-out normal windows with lower error."""
        e = self.raw_error(X)
        return np.searchsorted(self.ref_errors, e, side="right") / len(self.ref_errors)

    def top_anomalous_features(self, x_row, names, k=2):
        e = self._errors(np.asarray(x_row, dtype=np.float64).reshape(1, -1), per_feature=True)[0]
        order = np.argsort(e)[::-1][:k]
        return [(names[i], float(e[i])) for i in order]
