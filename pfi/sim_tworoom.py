"""Simulator copies for TwoRoom: recording of executed plans and oracle predictor.

Same output as pfi.sim_pusht.PlanHook and pfi.sim_mujoco.CubeCheckHook (onpolicy.npz: env, k, chosen, z0, z, act,
pred_cost), so pfi.onpolicy and pfi.finetune work unchanged.

TwoRoom is deterministic and its whole physical state is the agent position (walls, doors and speed are fixed after
reset).  A deep copy of the evaluation environment, with the agent moved to the current position, therefore reproduces
the environment exactly.  Candidates are executed with the same float32 actions that the environment receives, and the
frame after every action block is rendered by the copy and encoded like the observations of the evaluation.
"""
from __future__ import annotations

import copy

import numpy as np


def supports(env_name):
    return "TwoRoom" in str(env_name)


class NoPool:
    """Stand-in for SimPool (pfi.evaluate closes it at the end); TwoRoom copies run in-process."""
    workers = 0

    def close(self):
        pass


def _pos_of(info, b, scaler):
    """Processed proprio of the solver's info dict -> raw agent position (2,) of env b at the last history step."""
    v = info["proprio"]
    x = v[b].reshape(-1, v.shape[-1])[-1].detach().double().cpu().numpy()
    return x * scaler.scale_ + scaler.mean_


def _live_pos(env):
    return np.asarray(env.agent_position.detach().cpu().numpy(), np.float64)


def match_env(envs, pos):
    P = np.stack([_live_pos(e) for e in envs])
    d = np.abs(P - np.asarray(pos)[None]).max(1)
    i = int(np.argmin(d))
    return i, float(d[i])


def env_actions(scaler, norm):
    """Normalised (..., A) planner actions -> the float32 env actions the world sends to env.step."""
    return (np.asarray(norm, np.float64) * scaler.scale_ + scaler.mean_).astype(np.float32)


class TwoRoomHook:
    """Wraps solver.solve (interface of pfi.sim_mujoco.CubeCheckHook): simulator check of the executed plans and, with
    replay=K, the executed plan and the K lowest-cost candidates of CEM's last iteration run in a copy of the env."""

    def __init__(self, solver, world, process, plan_cfg, model=None, audit=False, replay=None):
        import torch
        self.solver, self.model = solver, model
        self.envs = [e.unwrapped for e in world.envs.envs]
        self.sc_a, self.sc_p = process["action"], process["proprio"]
        self.block, self.R = int(plan_cfg.action_block), int(plan_cfg.receding_horizon)
        self.audit = False                        # the audit is not implemented for TwoRoom
        self.replay = int(replay) if (replay is not None and model is not None) else None
        self.copies = {}
        self.prev, self.check, self.nplan, self.clips, self.last = {}, [], {}, [], {}
        self.orig = solver.solve
        solver.solve = self.solve
        if self.replay is not None:
            orig_cost = model.get_cost

            def get_cost(info_dict, cand):
                c = orig_cost(info_dict, cand)
                for b in range(cand.shape[0]):
                    i, _ = match_env(self.envs, _pos_of(info_dict, b, self.sc_p))
                    self.last[i] = (cand[b].detach().float().cpu(), c[b].detach().float().cpu())
                return c

            model.get_cost = get_cost
        self._torch = torch

    def _copy(self, i):
        if i not in self.copies:
            self.copies[i] = copy.deepcopy(self.envs[i])
        return self.copies[i]

    def _run(self, i, pos, actions, keep_every, render):
        """actions (n, T, A) float32 from agent position pos -> positions (n, K, 2), frames (n, K, R, R, 3) or None."""
        torch = self._torch
        e = self._copy(i)
        n, T = actions.shape[:2]
        rec = list(range(keep_every, T + 1, keep_every)) if (keep_every and T) else [T]
        P = np.zeros((n, len(rec), 2))
        F = None
        for j in range(n):
            e.agent_position = torch.as_tensor(np.asarray(pos, np.float32), dtype=torch.float32)
            if T == 0:
                P[j, 0] = _live_pos(e)
                if render:
                    f = e.render()
                    F = np.zeros((n, 1) + f.shape, np.uint8) if F is None else F
                    F[j, 0] = f
                continue
            r = 0
            for t in range(T):
                e.step(actions[j, t])
                if r < len(rec) and t + 1 == rec[r]:
                    P[j, r] = _live_pos(e)
                    if render:
                        f = e.render()
                        F = np.zeros((n, len(rec)) + f.shape, np.uint8) if F is None else F
                        F[j, r] = f
                    r += 1
        return P, F

    def solve(self, info_dict, init_action=None):
        out = self.orig(info_dict, init_action=init_action)
        try:
            self.after(info_dict, out)
        except Exception as ex:  # diagnostics must never break the eval
            import traceback
            traceback.print_exc()
            print("tworoom hook error:", ex, flush=True)
        return out

    def after(self, info_dict, out):
        torch = self._torch
        acts = out["actions"].detach().float().cpu().numpy()                     # (B, H, block * A) normalised
        A = self.sc_a.mean_.shape[0]
        for b in range(acts.shape[0]):
            i, _ = match_env(self.envs, _pos_of(info_dict, b, self.sc_p))
            if i in self.prev:
                p0, a0 = self.prev.pop(i)
                P, _ = self._run(i, p0, a0[None], 0, False)
                self.check.append(float(np.abs(P[0, -1] - _live_pos(self.envs[i])).max()))
            pos = _live_pos(self.envs[i])
            self.prev[i] = (pos, env_actions(self.sc_a, acts[b, :self.R].reshape(self.R * self.block, A)))
            k = self.nplan.get(i, 0)
            self.nplan[i] = k + 1
            if self.replay is not None and i in self.last:
                with torch.no_grad():
                    self._record_segments(i, k, out["actions"][b], pos)

    def _record_segments(self, i, k, plan, pos):
        torch = self._torch
        from pfi.sim_pusht import encode_frames
        cand, cost = self.last.pop(i)
        top = torch.argsort(cost)[:self.replay]
        seqs = torch.cat([plan[None].detach().float().cpu(), cand[top]], 0)       # (1 + K, H, block * A)
        n, H = seqs.shape[:2]
        A = self.sc_a.mean_.shape[0]
        raw = env_actions(self.sc_a, seqs.numpy().reshape(n, H * self.block, A))  # (1 + K, H * block, A)
        dev = next(self.model.parameters()).device
        _, f0 = self._run(i, pos, raw[:1, :0], 0, True)
        _, fr = self._run(i, pos, raw, self.block, True)
        z0 = encode_frames(self.model, f0[:, 0], dev)[0].float().cpu().numpy()
        z = encode_frames(self.model, fr.reshape(-1, *fr.shape[2:]), dev).float().cpu().numpy().reshape(n, H, -1)
        pc = [float("nan")] + [float(cost[t]) for t in top]
        for j in range(n):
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
            s["sim_check"] = {"n": len(c), "pos_px_mean": float(c.mean()), "pos_px_max": float(c.max())}
        return s

    def save(self, path, successes):
        return None


# ------------------------------------------------------------------------------------------------- oracle predictor
# Oracle predictor for TwoRoom (pfi.evaluate oracle=latent|state), the same experiment as sim_pusht (PushT) and
# sim_mujoco (Cube, Reacher): every CEM candidate is executed from the env's exact current state, its final frame is
# rendered and encoded, and the installed cost scores it against the goal embedding.  TwoRoom's whole state is the
# agent position, so the candidates are simulated in one batch: BatchSim replicates TwoRoomEnv.step (float32 move,
# border clamp, wall / door test in float64, as the env does) and TwoRoomEnv._render_frame (static walls / doors /
# target, then the agent's Gaussian dot blended in float32) on the GPU.  check_batch_sim() compares both against the
# env itself; install_oracle_cost_tworoom runs it once per eval and prints the result.
DOOR_MARGIN = 1.75          # TwoRoomEnv._apply_collisions


def _params_key(env):
    vs = env.variation_space
    return (float(vs["agent"]["speed"].value.item()), float(vs["agent"]["radius"].value.item()),
            tuple(float(c) for c in vs["agent"]["color"].value), env.wall_thickness // 2, int(env.wall_axis),
            tuple((float(env.door_positions[i]), float(env.door_sizes[i])) for i in range(env.num_doors)),
            tuple(float(v) for v in env.target_position), tuple(float(c) for c in vs["background"]["color"].value))


class BatchSim:
    """Vectorised TwoRoomEnv.step / render for one env with its current walls, doors, speed and colours."""

    def __init__(self, env, device):
        import torch
        vs = env.variation_space
        self.env, self.dev, self.key = env, device, _params_key(env)
        self.speed = float(vs["agent"]["speed"].value.item())
        self.r = float(vs["agent"]["radius"].value.item())
        self.color = [float(c) for c in vs["agent"]["color"].value]
        self.bs, self.size = float(env.BORDER_SIZE), env.IMG_SIZE
        self.half, self.c, self.axis = env.wall_thickness // 2, float(env.WALL_CENTER), int(env.wall_axis)
        self.doors = [(float(env.door_positions[i]), float(env.door_sizes[i])) for i in range(env.num_doors)]
        far = torch.tensor([-1.0e4, -1.0e4], dtype=torch.float32)   # agent dot = 0 everywhere -> static image only
        self.static = env._render_frame(agent_pos=far).to(device)     # (3, H, W) uint8
        self.gx, self.gy = env.grid_x.to(device), env.grid_y.to(device)

    def _in_door(self, u):
        m = np.zeros(u.shape, bool)
        for c, s in self.doors:
            m |= ((c - s - DOOR_MARGIN) <= u) & (u <= (c + s + DOOR_MARGIN))
        return m

    def step(self, p, a):
        """p (n, 2) float32 positions, a (n, 2) float32 env actions -> (n, 2) float32 next positions."""
        import torch
        at = torch.clamp(torch.as_tensor(a, dtype=torch.float32), -1.0, 1.0)
        nxt = (torch.as_tensor(p, dtype=torch.float32) + at * self.speed).numpy().astype(np.float64)
        lo, hi = self.bs + self.r, self.size - self.bs - self.r
        q = np.minimum(np.maximum(nxt, lo), hi).astype(np.float32)          # border clamp, then float32 as the env
        k = 0 if self.axis == 1 else 1                                         # coordinate that crosses the wall
        x1 = p[:, k].astype(np.float64)
        x2, u = q[:, k].astype(np.float64), q[:, 1 - k].astype(np.float64)
        e_lo = (self.c - self.half) - self.r
        e_hi = (self.c + self.half) + self.r
        door = self._in_door(u)
        first = x1 < self.c
        q[first & (x2 > e_lo) & ~door, k] = np.float32(e_lo - 0.5)
        q[~first & (x2 < e_hi) & ~door, k] = np.float32(e_hi + 0.5)
        return q

    def run(self, p0, acts):
        """p0 (2,) float32, acts (n, T, 2) float32 -> final positions (n, 2) float32."""
        p = np.repeat(np.asarray(p0, np.float32)[None], acts.shape[0], 0)
        for t in range(acts.shape[1]):
            p = self.step(p, acts[:, t])
        return p

    def render(self, pos, chunk=150):
        """(n, 2) float32 positions -> (n, 3, H, W) uint8 frames on the device."""
        import torch
        out = []
        std = max(1e-6, self.r)
        for i in range(0, len(pos), chunk):
            q = torch.as_tensor(np.asarray(pos[i:i + chunk], np.float32), device=self.dev)
            dx = self.gx[None] - q[:, 0, None, None]
            dy = self.gy[None] - q[:, 1, None, None]
            dot = torch.exp(-(dx * dx + dy * dy) / (2.0 * std * std))
            m = dot.amax(dim=(1, 2), keepdim=True)
            dot = torch.where(m > 0, dot / torch.where(m > 0, m, torch.ones_like(m)), dot)
            a = dot.clamp(0, 1)
            img = self.static.to(torch.float32)[None].repeat(len(q), 1, 1, 1)
            for ch in range(3):
                img[:, ch] = img[:, ch] * (1.0 - a) + self.color[ch] * a
            out.append(img.to(torch.uint8))
        return torch.cat(out)


def encode_chw(model, frames, batch=512):
    """uint8 (N, 3, R, R) frames on the model's device -> (N, D) embeddings (as pfi.sim_pusht.encode_frames)."""
    import stable_pretraining as spt
    import torch
    st = spt.data.dataset_stats.ImageNet
    dev = frames.device
    mean = torch.tensor(st["mean"], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(st["std"], device=dev, dtype=torch.float32).view(1, 3, 1, 1)
    out = []
    for i in range(0, len(frames), batch):
        x = frames[i:i + batch].float() / 255
        out.append(model.encode({"pixels": ((x - mean) / std)[:, None]})["emb"][:, 0])
    return torch.cat(out)


def check_batch_sim(env, device, n=64, T=25, seed=0):
    """BatchSim vs the env itself (a deep copy) on random actions from the env's current state: max position
    difference (px) and rendered-pixel differences."""
    import torch
    rng = np.random.default_rng(seed)
    e = copy.deepcopy(env)
    bs = BatchSim(e, device)
    p0 = np.asarray(e.agent_position.numpy(), np.float32)
    acts = rng.uniform(-1.3, 1.3, size=(n, T, 2)).astype(np.float32)
    ref = np.zeros((n, 2), np.float32)
    frames = []
    for j in range(n):
        e.agent_position = torch.as_tensor(p0, dtype=torch.float32)
        for t in range(T):
            e.step(acts[j, t])
        ref[j] = e.agent_position.numpy()
        frames.append(e.render())
    got = bs.run(p0, acts)
    f_ref = torch.as_tensor(np.stack(frames)).permute(0, 3, 1, 2).to(device)
    f_got = bs.render(got)
    d = (f_ref.int() - f_got.int()).abs()
    return {"pos_max_px": float(np.abs(got - ref).max()), "pix_max": int(d.max()),
            "pix_frac_diff": float((d > 0).float().mean()), "n": n, "T": T}


def install_oracle_cost_tworoom(model, world, process, plan_cfg, mode, sim=None):
    """Replace model.get_cost: TwoRoom candidates are simulated from the true state instead of rolled out by the
    predictor (mode latent: final frame encoded, scored by model.criterion; mode state: true distance to the target)."""
    import time

    import torch
    from pfi.sim_pusht import _cur_pixels, goal_emb
    assert mode in ("latent", "state"), mode
    envs = [e.unwrapped for e in world.envs.envs]
    sc_a, sc_p = process["action"], process["proprio"]
    block = int(plan_cfg.action_block)
    stats = {"calls": 0, "candidates": 0, "sim_s": 0.0, "enc_s": 0.0, "match_max": 0.0, "render_check": None,
             "batch_sim_check": []}
    model._oracle_stats = stats
    cache = {}

    def get_cost(info, cand):
        B, S, H, _ = cand.shape
        dev = cand.device
        raw = env_actions(sc_a, cand.detach().double().cpu().numpy().reshape(B, S, H * block, -1))
        out = []
        for b in range(B):
            i, d = match_env(envs, _pos_of(info, b, sc_p))
            stats["match_max"] = max(stats["match_max"], d)
            env = envs[i]
            bsim = cache.get(i)
            if bsim is None or bsim.key != _params_key(env):
                bsim = cache[i] = BatchSim(env, dev)
                if len(stats["batch_sim_check"]) < 3:        # first three env layouts
                    chk = check_batch_sim(env, dev, seed=len(stats["batch_sim_check"]))
                    stats["batch_sim_check"].append(chk)
                    print(f"oracle batch-sim check (vs env.step / env.render): {chk}", flush=True)
            t0 = time.time()
            p0 = np.asarray(env.agent_position.detach().cpu().numpy(), np.float32)
            fin = bsim.run(p0, raw[b])
            stats["sim_s"] += time.time() - t0
            if mode == "state":
                tgt = env.target_position.detach().cpu().numpy().astype(np.float64)
                c = torch.as_tensor(np.linalg.norm(fin.astype(np.float64) - tgt, axis=1), device=dev,
                                    dtype=torch.float32)
            else:
                t0 = time.time()
                ge = goal_emb(model, info, b)
                z = encode_chw(model, bsim.render(fin))
                c = model.criterion({"predicted_emb": z[None, :, None, :], "goal_emb": ge})[0].float()
                stats["enc_s"] += time.time() - t0
            if stats["render_check"] is None:
                x = encode_chw(model, bsim.render(p0[None]))
                y = model.encode({"pixels": _cur_pixels(info, b)[None, None].to(dev)})["emb"][:, 0]
                stats["render_check"] = float((x - y).norm())
                print(f"oracle render check: |emb(batch render) - emb(env obs)| = {stats['render_check']:.3g} "
                      f"(|emb| = {float(y.norm()):.3g}); state match {d:.2g} px", flush=True)
            out.append(c)
        stats["calls"] += 1
        stats["candidates"] += B * S
        return torch.stack(out)

    model.get_cost = get_cost
    return stats
