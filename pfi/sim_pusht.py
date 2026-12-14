"""Simulator copies for PushT: oracle predictor, audit of the selected plans, and recording of executed plans.

oracle=latent|state   The rollout of the world model is replaced by the simulator (Sec. 3.4 of the paper).  Every CEM
                      candidate is executed from the exact current physical state in a copy of the PushT simulator.
      latent          The final frame is rendered and encoded, and the installed planning cost scores it against the
                      goal latent: planning with an oracle predictor, same cost, same search.
      state           The candidates are scored by the true distance to the goal state.
audit=True            Planning is unchanged.  At every replanning step the selected plan is rolled out by the world
                      model and executed in a simulator copy; predicted and true latents are stored per action block
                      (Fig. 4 of the paper) -> audit.npz
replay=K (K >= 0)     Recording.  The executed plan is run in a simulator copy from the true state and the true latents
                      after every action block are stored -> onpolicy.npz (pfi.onpolicy).  With K > 0 the K lowest-cost
                      candidates of the last CEM iteration are replayed and stored in the same way.  The reported runs
                      use K = 8; K = 0 gives an equally good planner (supplementary material).

The hook also checks the simulator copy against the environment: when an environment replans, the executed part of the
previous plan is re-simulated from the state recorded at the previous replanning step and compared with the state that
the environment reached.

Simulation workers are forked processes (create the SimPool before CUDA is initialised); each keeps one PushT
environment and rebuilds its physics space for every candidate, so candidates do not share cached contacts.
"""
from __future__ import annotations

import os
import time

import numpy as np

_ENV = None


# ----------------------------------------------------------------------------------------------------------- simulator
def _make_env(resolution=224):
    from stable_worldmodel.envs.pusht.env import PushT
    env = PushT(resolution=resolution, render_mode="rgb_array")
    env.reset(seed=0)
    return env


def phys_state(env):
    """Exact physical state of a PushT env: agent (kinematic body) and block (dynamic body)."""
    a, b = env.agent, env.block
    return (tuple(a.position), tuple(a.velocity), float(a.angle), float(a.angular_velocity),
            tuple(b.position), tuple(b.velocity), float(b.angle), float(b.angular_velocity))


def set_phys(env, p):
    """Fresh pymunk space, then the exact state.  Angle before position: pymunk keeps the centre of gravity fixed when
    the angle changes, so this order puts the body origin exactly at `position` (as PushT._set_state does)."""
    env._setup()
    ap, av, aa, aw, bp, bv, ba, bw = p
    for body, pos, vel, ang, angv in ((env.agent, ap, av, aa, aw), (env.block, bp, bv, ba, bw)):
        body.angle = ang
        body.position = pos
        body.velocity = vel
        body.angular_velocity = angv
        env.space.reindex_shapes_for_body(body)     # refresh the shapes' cached geometry (drawn by render())


def _simulate(job):
    """job = (phys, goal_state, actions (n, T, A) env actions, keep_every, render) ->
    states (n, K, 7), frames (n, K, R, R, 3) uint8 or None, hit (n,) = the env's success test passed at some step.
    Recorded steps: every keep_every-th step (K = T // keep_every), or only the last step if keep_every == 0
    (T == 0: the start state itself)."""
    global _ENV
    if _ENV is None:
        _ENV = _make_env()
    env = _ENV
    phys, goal, actions, keep_every, render = job
    actions = np.asarray(actions, np.float64)
    n, T = actions.shape[:2]
    rec = list(range(keep_every, T + 1, keep_every)) if (keep_every and T) else [T]
    R = env.render_size
    states = np.zeros((n, len(rec), 7))
    frames = np.zeros((n, len(rec), R, R, 3), np.uint8) if render else None
    hit = np.zeros(n, bool)
    goal = np.asarray(goal, np.float64)
    for i in range(n):
        set_phys(env, phys)
        env.goal_state = goal
        if T == 0:
            states[i, 0] = env._get_obs()
            if render:
                frames[i, 0] = env.render()
            continue
        j = 0
        for t in range(T):
            _, _, term, _, _ = env.step(actions[i, t])
            hit[i] |= bool(term)
            if j < len(rec) and t + 1 == rec[j]:
                states[i, j] = env._get_obs()
                if render:
                    frames[i, j] = env.render()
                j += 1
    return states, frames, hit


def _init_worker():
    global _ENV
    try:
        import cv2
        cv2.setNumThreads(1)
    except Exception:
        pass
    _ENV = _make_env()


class SimPool:
    """Runs _simulate jobs split over `workers` forked processes (0: in this process)."""

    def __init__(self, workers=0):
        self.workers = int(workers)
        self.pool = None
        if self.workers > 0:
            import multiprocessing as mp
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                os.environ.setdefault(k, "1")
            self.pool = mp.get_context("fork").Pool(self.workers, initializer=_init_worker)

    def run(self, phys, goal, actions, keep_every=0, render=False):
        n = len(actions)
        if self.pool is None or n < 2:
            return _simulate((phys, goal, actions, keep_every, render))
        chunks = [c for c in np.array_split(np.arange(n), min(self.workers, n)) if len(c)]
        res = self.pool.map(_simulate, [(phys, goal, actions[c], keep_every, render) for c in chunks])
        states = np.concatenate([r[0] for r in res])
        frames = np.concatenate([r[1] for r in res]) if render else None
        return states, frames, np.concatenate([r[2] for r in res])

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool = None


# ------------------------------------------------------------------------------------------------------------- helpers
def state_cost(states, goal):
    """(n, 7) states -> ||agent+block position - goal|| (px) + block angle difference (deg); 20 px ~ 20 deg as in the
    success test (4-d position difference < 20 and angle difference < 20 deg)."""
    g = np.asarray(goal, np.float64)
    pos = np.linalg.norm(states[:, :4] - g[:4], axis=1)
    ang = np.abs(states[:, 4] - g[4]) % (2 * np.pi)
    ang = np.minimum(ang, 2 * np.pi - ang)
    return pos + np.degrees(ang)


def raw_state(v, b, scaler):
    """Processed (StandardScaler) state tensor of the solver's info dict, (B, T, 7) or (B, S, T, 7) -> raw (7,) of
    env b at the last history step."""
    x = v[b].reshape(-1, v.shape[-1])[-1].detach().double().cpu().numpy()
    return x * scaler.scale_ + scaler.mean_


def match_env(envs, s7):
    """Index of the env whose current state is s7 (the solver only sees the replanning envs, not their indices)."""
    S = np.stack([e._get_obs() for e in envs])
    d = np.abs(S[:, :5] - np.asarray(s7)[:5]).max(1)
    i = int(np.argmin(d))
    return i, float(d[i])


def encode_frames(model, frames, device, batch=512):
    """uint8 (N, R, R, 3) -> (N, D) embeddings, with the eval's image transform (ImageNet normalisation)."""
    import stable_pretraining as spt
    import torch
    st = spt.data.dataset_stats.ImageNet
    mean = torch.tensor(st["mean"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(st["std"], device=device, dtype=torch.float32).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(frames), batch):
        x = torch.from_numpy(np.ascontiguousarray(frames[i:i + batch])).to(device).permute(0, 3, 1, 2).float() / 255
        out.append(model.encode({"pixels": ((x - mean) / std)[:, None]})["emb"][:, 0])
    return torch.cat(out)


def goal_emb(model, info, b):
    """(1, T, D) goal embedding of env b; cached in the (solver's) info dict like LeWM.get_cost does."""
    if "goal_emb" not in info:
        px = info["goal"]
        px = px[:, 0] if px.ndim == 6 else px            # (B, S, T, C, H, W) expanded by the solver -> (B, T, C, H, W)
        info["goal_emb"] = model.encode({"pixels": px})["emb"]
    return info["goal_emb"][b:b + 1]


def _cur_pixels(info, b):
    px = info["pixels"]
    px = px[b, 0] if px.ndim == 6 else px[b]           # (T, C, H, W)
    return px[-1]


# ------------------------------------------------------------------------------------------------------------- oracle
def install_oracle_cost(model, world, process, plan_cfg, mode, sim):
    """Replace model.get_cost: candidates are simulated from the true state instead of rolled out by the predictor."""
    import torch
    assert mode in ("latent", "state"), mode
    envs = [e.unwrapped for e in world.envs.envs]
    sc_s, sc_a = process["state"], process["action"]
    block = int(plan_cfg.action_block)
    stats = {"calls": 0, "candidates": 0, "sim_s": 0.0, "enc_s": 0.0, "match_max": 0.0, "render_check": None}
    model._oracle_stats = stats

    def get_cost(info, cand):
        B, S, H, _ = cand.shape
        dev = cand.device
        acts = cand.detach().double().cpu().numpy().reshape(B, S, H * block, -1) * sc_a.scale_ + sc_a.mean_
        out = []
        for b in range(B):
            i, d = match_env(envs, raw_state(info["state"], b, sc_s))
            stats["match_max"] = max(stats["match_max"], d)
            env = envs[i]
            phys, goal = phys_state(env), np.asarray(env.goal_state, np.float64)
            t0 = time.time()
            states, frames, _ = sim.run(phys, goal, acts[b], 0, mode == "latent")
            stats["sim_s"] += time.time() - t0
            if mode == "state":
                c = torch.as_tensor(state_cost(states[:, -1], goal), device=dev, dtype=torch.float32)
            else:
                t0 = time.time()
                ge = goal_emb(model, info, b)
                z = encode_frames(model, frames[:, -1], dev)
                c = model.criterion({"predicted_emb": z[None, :, None, :], "goal_emb": ge})[0].float()
                stats["enc_s"] += time.time() - t0
            if stats["render_check"] is None:
                _, f0, _ = sim.run(phys, goal, np.zeros((1, 0, acts.shape[-1])), 0, True)
                x = encode_frames(model, f0[:, 0], dev)
                y = model.encode({"pixels": _cur_pixels(info, b)[None, None].to(dev)})["emb"][:, 0]
                stats["render_check"] = float((x - y).norm())
                print(f"oracle render check: |emb(sim render) - emb(env obs)| = {stats['render_check']:.3g} "
                      f"(|emb| = {float(y.norm()):.3g}); state match {d:.2g}", flush=True)
            out.append(c)
        stats["calls"] += 1
        stats["candidates"] += B * S
        return torch.stack(out)

    model.get_cost = get_cost
    return stats


# --------------------------------------------------------------------------------------- solve hook: checks and audit
class PlanHook:
    """Wraps solver.solve.  For every replanning env: (1) re-simulates the executed part of its previous plan from the
    state recorded then and compares with the state it reached (simulator check); (2) with audit=True, rolls the chosen
    plan out with the world model and in the simulator (audit)."""

    def __init__(self, solver, model, world, process, plan_cfg, sim, audit=False, replay=None):
        self.model, self.sim, self.audit = model, sim, bool(audit)
        self.replay = None if replay is None else int(replay)
        self.envs = [e.unwrapped for e in world.envs.envs]
        self.sc_s, self.sc_a = process["state"], process["action"]
        self.block, self.R, self.H = int(plan_cfg.action_block), int(plan_cfg.receding_horizon), int(plan_cfg.horizon)
        self.prev = {}                  # env -> (phys, executed raw actions)
        self.nplan = {}                 # env -> number of plans so far
        self.check = []                 # (agent px, block px, angle deg) differences sim vs env
        self.rows = []
        self.clips = []                 # recording: (start embedding, candidate actions, true block embeddings)
        self.last = {}                  # env -> (candidates, costs) of the last cost call (= CEM's last iteration)
        self.orig = solver.solve
        solver.solve = self.solve
        if self.replay is not None:
            orig_cost = model.get_cost

            def get_cost(info_dict, cand):
                c = orig_cost(info_dict, cand)
                for b in range(cand.shape[0]):
                    i, _ = match_env(self.envs, raw_state(info_dict["state"], b, self.sc_s))
                    self.last[i] = (cand[b].detach().float().cpu(), c[b].detach().float().cpu())
                return c

            model.get_cost = get_cost

    def solve(self, info_dict, init_action=None):
        out = self.orig(info_dict, init_action=init_action)
        try:
            self.after(info_dict, out)
        except Exception as e:  # diagnostics must never break the eval
            import traceback
            traceback.print_exc()
            print("plan hook error:", e, flush=True)
        return out

    def _raw_actions(self, plan):
        a = plan.detach().double().cpu().numpy()
        return a.reshape(len(a) * self.block, -1) * self.sc_a.scale_ + self.sc_a.mean_

    def after(self, info, out):
        import torch
        acts = out["actions"]                                   # (B, H, block*A) normalised
        for b in range(acts.shape[0]):
            s7 = raw_state(info["state"], b, self.sc_s)
            i, d = match_env(self.envs, s7)
            env = self.envs[i]
            phys, goal = phys_state(env), np.asarray(env.goal_state, np.float64)
            if i in self.prev:
                p0, a0 = self.prev[i]
                st, _, _ = self.sim.run(p0, goal, a0[None], 0, False)
                e = st[0, -1] - s7
                ang = abs(e[4]) % (2 * np.pi)
                self.check.append((float(np.linalg.norm(e[:2])), float(np.linalg.norm(e[2:4])),
                                   float(np.degrees(min(ang, 2 * np.pi - ang)))))
            raw = self._raw_actions(acts[b])
            self.prev[i] = (phys, raw[:self.R * self.block])
            k = self.nplan.get(i, 0)
            self.nplan[i] = k + 1
            if self.audit:
                with torch.no_grad():
                    self.rows.append(self._audit(info, b, i, k, acts[b], raw, phys, goal, s7, out))
            if self.replay is not None and i in self.last:
                with torch.no_grad():
                    self._record_segments(i, k, acts[b], phys, goal)

    def _audit(self, info, b, i, k, plan, raw, phys, goal, s7, out):
        import torch
        model = self.model
        dev = next(model.parameters()).device
        dt = next(model.parameters()).dtype
        ib = {}
        for key, v in info.items():                           # the solver's expansion, for one env and one sample
            if torch.is_tensor(v):
                v = v[b:b + 1].to(device=dev, dtype=dt if v.is_floating_point() else None).unsqueeze(1)
            elif isinstance(v, np.ndarray):
                v = v[b:b + 1][:, None]
            else:
                continue
            ib[key] = v
        pred_cost = float(model.get_cost(ib, plan[None, None].to(device=dev, dtype=dt))[0, 0])
        pe = ib["predicted_emb"][0, 0].float()                  # (T_hist + H, D)
        H = plan.shape[0]
        states, frames, hit = self.sim.run(phys, goal, raw[None], self.block, True)
        z = encode_frames(model, frames[0], dev)                # (H, D) true embeddings after each block
        ge = ib["goal_emb"]
        true_cost = float(model.criterion({"predicted_emb": z[None, None, -1:, :], "goal_emb": ge})[0, 0])
        return {"env": i, "k": k, "cur_state": s7, "goal_state": goal, "plan": plan.float().cpu().numpy(),
                "z0": pe[-H - 1].cpu().numpy(), "pred": pe[-H:].cpu().numpy(), "true": z.float().cpu().numpy(),
                "goal_emb": ge.reshape(-1, ge.shape[-1])[-1].float().cpu().numpy(), "true_states": states[0],
                "hit": bool(hit[0]), "pred_cost": pred_cost, "true_cost": true_cost,
                "cem_cost": float(out["costs"][b]) if len(out.get("costs", [])) > b else float("nan")}

    def _record_segments(self, i, k, plan, phys, goal):
        """The executed plan and the K lowest-cost candidates of CEM's last iteration, run in the simulator from the
        true state: segments (z_0, a_1:H, z_1:H) on the action sequences the planner selects (pfi.onpolicy)."""
        import torch
        cand, cost = self.last.pop(i)
        top = torch.argsort(cost)[:self.replay]
        seqs = torch.cat([plan[None].float(), cand[top]], 0)                       # (1 + K, H, block*A) normalised
        raw = np.stack([self._raw_actions(q) for q in seqs])                       # (1 + K, H*block, A)
        dev = next(self.model.parameters()).device
        _, f0, _ = self.sim.run(phys, goal, raw[:1, :0], 0, True)                 # start frame
        _, fr, _ = self.sim.run(phys, goal, raw, self.block, True)                 # frames after each block
        z0 = encode_frames(self.model, f0[:, 0], dev)[0].float().cpu().numpy()
        z = encode_frames(self.model, fr.reshape(-1, *fr.shape[2:]), dev).float().cpu().numpy()
        z = z.reshape(len(raw), fr.shape[1], -1)
        pc = [float("nan")] + [float(cost[t]) for t in top]
        for j in range(len(raw)):
            self.clips.append({"env": i, "k": k, "chosen": j == 0, "z0": z0, "z": z[j], "act": raw[j].astype(np.float32),
                               "pred_cost": pc[j]})

    def save_clips(self, path):
        if not self.clips:
            return 0
        arr = {key: np.stack([np.asarray(c[key]) for c in self.clips]) for key in self.clips[0]}
        np.savez_compressed(path, **arr)
        return len(self.clips)

    def summary(self):
        s = {"n_plans": int(sum(self.nplan.values()))}
        if self.check:
            c = np.asarray(self.check)
            s["sim_check"] = {"n": len(c), "agent_px_mean": float(c[:, 0].mean()), "agent_px_max": float(c[:, 0].max()),
                              "block_px_mean": float(c[:, 1].mean()), "block_px_max": float(c[:, 1].max()),
                              "angle_deg_mean": float(c[:, 2].mean()), "angle_deg_max": float(c[:, 2].max())}
        return s

    def save(self, path, successes):
        if not self.rows:
            return None
        succ = np.asarray(successes, bool)
        keys = [k for k in self.rows[0]]
        arr = {k: np.stack([np.asarray(r[k]) for r in self.rows]) for k in keys}
        arr["success"] = succ[arr["env"]]
        np.savez_compressed(path, **arr)
        # printed summary: error of the predicted embedding per block, and the terminal cost the planner expected vs got
        pred, true, z0 = arr["pred"], arr["true"], arr["z0"]
        err = np.linalg.norm(pred - true, axis=-1)                       # (N, H)
        disp = np.linalg.norm(true - z0[:, None], axis=-1)
        rep = {"n": len(pred), "err_l2_by_block": err.mean(0).round(4).tolist(),
               "disp_l2_by_block": disp.mean(0).round(4).tolist()}
        for name, sel in (("success_eps", arr["success"]), ("failed_eps", ~arr["success"])):
            if sel.any():
                pc, tc = arr["pred_cost"][sel], arr["true_cost"][sel]
                rep[name] = {"n": int(sel.sum()), "pred_cost_mean": float(pc.mean()), "true_cost_mean": float(tc.mean()),
                             "true_gt_pred": float((tc > pc).mean()), "err_l2_last": float(err[sel, -1].mean())}
        return rep


# ------------------------------------------------------------------------------------------ clean goal / start frames
