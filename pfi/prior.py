"""Imitation prior (Sec. 4.1 of the paper): a goal-conditioned policy on the frozen latents, trained by behaviour cloning
with hindsight goals (Eq. 1), and its use in the planner.

Training (latents of all training frames from pfi.embed):
  python -m pfi.prior --emb Z.npy --data <dataset>.h5 --out <dir> --kmax 75            # prior pi_0 (PushT; 50 elsewhere)
  python -m pfi.prior --emb Z.npy --data <dataset>.h5 --out <dir> --kmax 75 \
      --emb2 traj/emb.npy --data2 traj/meta.h5 --mix2 0.5 --kmax2 200                  # distilled prior (Sec. 4.3)

In the planner (pfi.evaluate prior=<dir>): the prior mean is the initial CEM mean at every replanning step.  With
receding_horizon < horizon, CEM's warm start keeps the unexecuted blocks of the previous plan and the prior fills the
rest; the reported runs execute the whole plan (receding_horizon = horizon).
With prior_only=true the mean is executed without search; this is the imitation reference of the paper.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


class PriorNet(nn.Module):
    """MLP on (z_t, z_g, z_g - z_t) -> mean and log std of a diagonal Gaussian over the next L actions."""

    def __init__(self, d: int, out: int, hidden: int = 1024, layers: int = 4):
        super().__init__()
        mods, w = [], 3 * d
        for _ in range(layers):
            mods += [nn.Linear(w, hidden), nn.LayerNorm(hidden), nn.GELU()]
            w = hidden
        self.body = nn.Sequential(*mods)
        self.mu = nn.Linear(hidden, out)
        self.log_sd = nn.Linear(hidden, out)

    def forward(self, zc, zg):
        h = self.body(torch.cat([zc, zg, zg - zc], -1))
        return self.mu(h), self.log_sd(h).clamp(-5.0, 2.0)


def load_prior(path, device="cuda"):
    path = Path(path)
    cfg = json.load(open(path / "config.json"))
    net = PriorNet(cfg["D"], cfg["out"], cfg["hidden"], cfg["layers"])
    net.load_state_dict(torch.load(path / "weights.pt", map_location="cpu"))
    return net.to(device).eval().requires_grad_(False), cfg


# ----------------------------------------------------------------------------------------------- use in the planner
def _embed(model, info, device):
    """(n, D) latents of the current frame and of the goal frame from the planner's info dict."""
    t = {k: v for k, v in info.items() if torch.is_tensor(v)}
    t = {k: (v.to(device, torch.float32) if v.is_floating_point() else v.to(device)) for k, v in t.items()}
    goal = dict(t)
    goal["pixels"] = goal["goal"]
    for k in list(goal):
        if k.startswith("goal_"):
            goal[k[len("goal_"):]] = goal.pop(k)
    goal.pop("action", None)
    cur = dict(t)
    cur.pop("action", None)
    zg = model.encode(goal)["emb"]
    zc = model.encode(cur)["emb"]
    n = zc.shape[0]
    return zc.reshape(n, -1, zc.shape[-1])[:, -1].float(), zg.reshape(n, -1, zg.shape[-1])[:, -1].float()


def install_prior(model, solver, process, plan_cfg, path, only=False, device="cuda"):
    """Start every CEM search from the prior mean (only=False), or execute the prior mean without search (only=True).
    A warm start from the previous plan (init_action) keeps its blocks; the prior mean fills the remaining ones."""
    net, cfg = load_prior(path, device)
    H, block = int(plan_cfg.horizon), int(plan_cfg.action_block)
    A = int(cfg["A"])
    assert cfg["horizon"] * cfg["block"] >= H * block, (cfg["horizon"], cfg["block"], H, block)
    raw_mean = torch.tensor(cfg["a_mean"], dtype=torch.float32, device=device)
    raw_std = torch.tensor(cfg["a_std"], dtype=torch.float32, device=device)
    sc = process.get("action")                       # action normaliser of the planner
    p_mean = torch.tensor(np.asarray(sc.mean_), dtype=torch.float32, device=device) if sc is not None else torch.zeros_like(raw_mean)
    p_std = torch.tensor(np.asarray(sc.scale_), dtype=torch.float32, device=device) if sc is not None else torch.ones_like(raw_std)

    @torch.no_grad()
    def predict(info):
        """(n, H, block * A) mean and std in the planner's normalised action units."""
        zc, zg = _embed(model, info, device)
        mu, lsd = net(zc, zg)
        n = mu.shape[0]
        mu = mu.view(n, -1, A)[:, :H * block]
        sd = lsd.exp().view(n, -1, A)[:, :H * block]
        mu_p = (mu * raw_std + raw_mean - p_mean) / p_std
        sd_p = sd * raw_std / p_std
        return mu_p.reshape(n, H, block * A), sd_p.reshape(n, H, block * A).clamp_min(1e-3)

    orig_solve = solver.solve

    def solve(info_dict, init_action=None):
        mu, sd = predict(info_dict)
        if only:
            a = mu.detach().cpu()
            return {"actions": a, "costs": [0.0] * a.shape[0], "mean": [a], "var": [sd.cpu()]}
        ia = mu if init_action is None else torch.cat([init_action.to(mu.device, mu.dtype), mu[:, init_action.shape[1]:]], 1)
        return orig_solve(info_dict, init_action=ia)

    solver.solve = solve


# ----------------------------------------------------------------------------------------------------------- training
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", required=True, help="(N, D) latents of every frame of the data set (pfi.embed)")
    ap.add_argument("--data", required=True, help="data set .h5 (action, ep_len, ep_offset)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--horizon", type=int, default=5, help="action blocks per plan")
    ap.add_argument("--block", type=int, default=5, help="environment steps per action block")
    ap.add_argument("--kmin", type=int, default=5, help="hindsight goals: at least kmin steps ahead")
    ap.add_argument("--kmax", type=int, default=50, help="hindsight goals: at most kmax steps ahead")
    ap.add_argument("--hidden", type=int, default=1024)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--steps", type=int, default=40000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--val_eps", type=float, default=0.02)
    ap.add_argument("--emb2", default=None, help="second data set: executed planner trajectories (pfi.onpolicy trajectories)")
    ap.add_argument("--data2", default=None)
    ap.add_argument("--mix2", type=float, default=0.0, help="fraction of every batch drawn from the second data set")
    ap.add_argument("--stride2", type=int, default=5, help="the second data set has latents every stride2 steps")
    ap.add_argument("--kmax2", type=int, default=0, help="largest goal offset in the second data set (0: same as --kmax)")
    ap.add_argument("--log_every", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    dev = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    import h5py
    with h5py.File(args.data, "r") as f:
        act = f["action"][:].reshape(len(f["action"]), -1).astype(np.float64)
        ep_len, ep_off = f["ep_len"][:].astype(np.int64), f["ep_offset"][:].astype(np.int64)
    ok = ~np.isnan(act).any(1)
    a_mean, a_std = act[ok].mean(0), act[ok].std(0)
    actn = np.nan_to_num((act - a_mean) / a_std, nan=0.0).astype(np.float32)
    Z = np.load(args.emb, mmap_mode="r")
    assert Z.shape[0] == act.shape[0], (Z.shape, act.shape)
    D, A = Z.shape[1], act.shape[1]
    L = args.horizon * args.block
    Zg = torch.from_numpy(np.ascontiguousarray(Z, dtype=np.float32)).to(dev)
    Ag = torch.from_numpy(actn).to(dev)

    # starts: steps t with a full chunk of L actions and at least kmin further steps inside the trajectory
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(ep_len))
    n_val = max(1, int(args.val_eps * len(ep_len)))
    val_eps, tr_eps = set(order[:n_val].tolist()), order[n_val:]

    def starts_of(eps):
        s, e = [], []
        for i in eps:
            n = ep_len[i] - max(L, args.kmin)
            if n > 0:
                s.append(ep_off[i] + np.arange(n))
                e.append(np.full(n, ep_off[i] + ep_len[i] - 1))
        return torch.from_numpy(np.concatenate(s)).to(dev), torch.from_numpy(np.concatenate(e)).to(dev)

    tr_s, tr_end = starts_of(tr_eps)
    va_s, va_end = starts_of(sorted(val_eps))
    chunk = torch.arange(L, device=dev)

    def batch(s, e, gen=None):
        """Current latent, hindsight goal latent k steps later on the same trajectory, and the next L actions."""
        k = torch.randint(args.kmin, args.kmax + 1, s.shape, device=dev, generator=gen)
        g = torch.minimum(s + k, e)
        a = Ag[s[:, None] + chunk[None]].reshape(len(s), L * A)
        return Zg[s], Zg[g], a

    use2 = bool(args.emb2) and args.mix2 > 0
    if use2:  # second data set: latents only on every stride2-th row, so starts and goals lie on those rows
        with h5py.File(args.data2, "r") as f:
            act2 = f["action"][:].reshape(len(f["action"]), -1).astype(np.float64)
            len2, off2 = f["ep_len"][:].astype(np.int64), f["ep_offset"][:].astype(np.int64)
        Z2 = np.load(args.emb2, mmap_mode="r")
        assert Z2.shape == (act2.shape[0], D) and act2.shape[1] == A, (Z2.shape, act2.shape, D, A)
        Z2g = torch.from_numpy(np.ascontiguousarray(Z2, dtype=np.float32)).to(dev)
        A2g = torch.from_numpy(np.nan_to_num((act2 - a_mean) / a_std, nan=0.0).astype(np.float32)).to(dev)
        st = args.stride2
        kmax2 = args.kmax2 or args.kmax
        klo, khi = max(1, -(-args.kmin // st)), max(1, kmax2 // st)
        perm2 = rng.permutation(len(len2))
        val2 = set(perm2[:max(1, int(0.05 * len(len2)))].tolist())

        def starts2(eps):
            s, e = [], []
            for i in eps:
                last = len2[i] - 1                          # row of the final latent (no action)
                ss = np.arange(0, last - L + 1, st)
                if len(ss):
                    s.append(off2[i] + ss)
                    e.append(np.full(len(ss), off2[i] + last))
            return torch.from_numpy(np.concatenate(s)).to(dev), torch.from_numpy(np.concatenate(e)).to(dev)

        tr2_s, tr2_e = starts2([i for i in range(len(len2)) if i not in val2])
        va2_s, va2_e = starts2(sorted(val2))

        def batch2(s, e, gen=None):
            k = st * torch.randint(klo, khi + 1, s.shape, device=dev, generator=gen)
            g = torch.minimum(s + k, e)
            return Z2g[s], Z2g[g], A2g[s[:, None] + chunk[None]].reshape(len(s), L * A)

    net = PriorNet(D, L * A, args.hidden, args.layers).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.wd)
    warm = max(1, args.steps // 100)

    def nll(mu, lsd, a):
        """Negative log-likelihood of the actions under the diagonal Gaussian (Eq. 1), up to a constant."""
        return (0.5 * ((a - mu) / lsd.exp()) ** 2 + lsd).mean()

    vgen = torch.Generator(device=dev).manual_seed(123)
    vidx = torch.randint(len(va_s), (min(50000, len(va_s)),), device=dev, generator=vgen)
    vz, vg, va = batch(va_s[vidx], va_end[vidx], vgen)
    if use2:
        vidx2 = torch.randint(len(va2_s), (min(20000, len(va2_s)),), device=dev, generator=vgen)
        vz2, vg2, va2 = batch2(va2_s[vidx2], va2_e[vidx2], vgen)

    @torch.no_grad()
    def validate():
        net.eval()
        mu, lsd = net(vz, vg)
        r = {"val_nll": float(nll(mu, lsd, va)), "val_mse": float(((mu - va) ** 2).mean())}
        if use2:
            mu2, lsd2 = net(vz2, vg2)
            r.update({"val2_nll": float(nll(mu2, lsd2, va2)), "val2_mse": float(((mu2 - va2) ** 2).mean())})
        net.train()
        return r

    cfg = {"D": int(D), "A": int(A), "out": int(L * A), "horizon": args.horizon, "block": args.block, "hidden": args.hidden,
           "layers": args.layers, "kmin": args.kmin, "kmax": args.kmax, "a_mean": a_mean.tolist(), "a_std": a_std.tolist(),
           "mix2": args.mix2, "stride2": args.stride2, "kmax2": args.kmax2 or args.kmax, "steps": args.steps, "lr": args.lr}
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    logf = open(out / "log.jsonl", "a")
    rec = {"step": 0, **validate()}
    print(rec, flush=True); logf.write(json.dumps(rec) + "\n")
    for step in range(1, args.steps + 1):
        lr = args.lr * min(1.0, step / warm) * 0.5 * (1 + math.cos(math.pi * step / args.steps))
        for gp in opt.param_groups:
            gp["lr"] = lr
        n2 = int(round(args.batch * args.mix2)) if use2 else 0
        i = torch.randint(len(tr_s), (args.batch - n2,), device=dev)
        z, zg, a = batch(tr_s[i], tr_end[i])
        if n2:
            j = torch.randint(len(tr2_s), (n2,), device=dev)
            z2, zg2, a2 = batch2(tr2_s[j], tr2_e[j])
            z, zg, a = torch.cat([z, z2]), torch.cat([zg, zg2]), torch.cat([a, a2])
        mu, lsd = net(z, zg)
        loss = nll(mu, lsd, a)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        if step % args.log_every == 0 or step == args.steps:
            rec = {"step": step, "loss": float(loss), "lr": lr, **validate(), "elapsed_s": time.time() - t0}
            print(rec, flush=True); logf.write(json.dumps(rec) + "\n"); logf.flush()
    torch.save(net.state_dict(), out / "weights.tmp")
    os.replace(out / "weights.tmp", out / "weights.pt")
    (out / "DONE").write_text(f"{time.time() - t0:.1f}\n")


if __name__ == "__main__":
    main()
