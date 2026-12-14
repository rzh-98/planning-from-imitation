"""Slow-feature cost (Sec. 4.2 of the paper): a closed-form reweighting of the frozen latent, without retraining.

On latent frames z of the training trajectories we solve the generalised eigenproblem
    C_delta v_i = lambda_i C v_i,     v_i^T C v_j = delta_ij,
where C is the latent covariance and C_delta the covariance of latent differences across one action block.  A small
lambda_i marks a slow direction.  The cost between a predicted latent z and the goal latent g is
    d_beta(z, g)^2 = sum_i lambda_i^(-beta) (v_i^T (z - g))^2,
a quadratic form ||(z - g) P||^2 with P = V diag(lambda^(-beta / 2)), so CEM uses it unchanged.  The paper uses beta = 2.
"""
from __future__ import annotations

import os

import numpy as np
import torch

from pfi.models import encode_images


def temporal_pairs(ep, step, stride):
    """Index pairs (a, b) of frames of one trajectory that are `stride` steps apart."""
    ep, step = np.asarray(ep), np.asarray(step)
    order = np.lexsort((step, ep))
    a, b = order[:-1], order[1:]
    ok = (ep[a] == ep[b]) & (step[b] - step[a] == stride)
    return a[ok], b[ok]


class SlowBasis:
    """Slow-feature basis of the latent frames Z (N, D) with trajectory index `ep` and step index `step`.

    lam (r,): slowness of each direction, ascending (slowest first).
    V (D, r): directions; y = (z - mu) @ V has unit covariance.
    raw_share (r,): share of the latent variance carried by each direction."""

    def __init__(self, Z, ep, step, stride, ridge=1e-6):
        Z = torch.as_tensor(Z).detach().double().cpu()
        a, b = temporal_pairs(ep, step, stride)
        if len(a) < 10:
            raise ValueError(f"only {len(a)} temporal pairs for D={Z.shape[1]}")
        self.mu = Z.mean(0)
        Zc = Z - self.mu
        C = Zc.T @ Zc / (len(Z) - 1)
        dZ = Z[b] - Z[a]
        Cd = dZ.T @ dZ / len(dZ)
        s, U = torch.linalg.eigh((C + C.T) / 2)
        keep = s > 0
        s = s[keep] + ridge * s.max()
        W = U[:, keep] / s.sqrt()[None, :]               # (D, r): whitening map
        M = W.T @ Cd @ W
        lam, Q = torch.linalg.eigh((M + M.T) / 2)        # ascending: slowest first
        self.lam = lam.clamp_min(1e-12)
        self.V = W @ Q
        self.n_pairs = int(len(a))
        self.rank = int(keep.sum())
        A = torch.linalg.pinv(self.V)                    # z - mu ~= y @ A
        self.raw_share = ((A ** 2).sum(1) / (A ** 2).sum()).float()

    def weights(self, beta: float) -> torch.Tensor:
        """lambda^(-beta), normalised to 1 for the slowest direction.  beta = 0 is the whitened distance."""
        return (self.lam / self.lam[0]) ** (-float(beta))

    def projector(self, beta: float = 2.0, device="cpu", dtype=torch.float32) -> torch.Tensor:
        """P (D, r) such that d_beta(z, g)^2 = ||(z - g) @ P||^2."""
        P = self.V * self.weights(beta).sqrt()[None, :]
        return P.to(device, dtype)


def load_frames(model, h5_path, n_frames=20000, stride=5, device="cuda", seed=0, cache=None, chunk=20):
    """Latents of about `n_frames` training frames for the slow-feature basis: runs of `chunk` consecutive frames at
    action-block boundaries, drawn at random.  Returns (Z on device, ep, step); cached in `cache` (.npz) if given.
    A cache written for another data set or other settings raises an error instead of being reused."""
    meta = np.array([os.path.basename(str(h5_path)), str(n_frames), str(stride), str(seed), str(chunk)])
    if cache and os.path.exists(cache):
        d = np.load(cache)
        if "meta" in d.files and [str(x) for x in d["meta"]] != [str(x) for x in meta]:
            raise ValueError(f"sfa_cache {cache} holds frames of {[str(x) for x in d['meta']]}, not of {[str(x) for x in meta]} "
                             "(data set, frames, stride, seed, chunk); pass another sfa_cache path")
        return torch.from_numpy(d["Z"]).to(device), d["ep"], d["step"]
    import h5py
    import hdf5plugin  # noqa: F401  (compression filter of the released data sets)
    with h5py.File(h5_path, "r") as f:
        ep_col = "episode_idx" if "episode_idx" in f else "ep_idx"
        ep_all, step_all = f[ep_col][:], f["step_idx"][:]
        cand = np.nonzero(step_all % stride == 0)[0]
        rng = np.random.default_rng(seed)
        starts = rng.choice(max(1, len(cand) - chunk), size=max(1, n_frames // chunk), replace=False)
        rows = np.unique(np.concatenate([cand[s:s + chunk] for s in starts]))
        Z = []
        for i in range(0, len(rows), 1024):
            px = torch.as_tensor(f["pixels"][rows[i:i + 1024]]).permute(0, 3, 1, 2)
            Z.append(encode_images(model, px, device=device))
        Z = torch.cat(Z)
        ep, step = ep_all[rows], step_all[rows]
    if cache:
        os.makedirs(os.path.dirname(cache) or ".", exist_ok=True)
        tmp = cache + f".tmp{os.getpid()}.npz"
        np.savez(tmp, Z=Z.cpu().numpy(), ep=ep, step=step, meta=meta)
        os.replace(tmp, cache)
    return Z, ep, step


def install_sfa_cost(model, P):
    """Replace the planning cost of the world model: cost = ||(predicted final latent - goal latent) @ P||^2."""
    P = P.float()

    def criterion(info_dict):
        pred = info_dict["predicted_emb"][..., -1, :]            # (B, S, D): final latent of every candidate plan
        goal = info_dict["goal_emb"]
        D = pred.shape[-1]
        g = goal.reshape(goal.shape[0], -1, D)[:, -1]           # (B, D): goal latent of every environment
        diff = (pred - g[:, None, :].to(pred.dtype)).float()
        return ((diff @ P.to(pred.device)) ** 2).sum(-1)

    model.criterion = criterion
    return model
