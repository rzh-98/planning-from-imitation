"""Simulator copies for the MuJoCo tasks (OGBench Cube, DMC Reacher): oracle predictor, audit, and recording.

Same functions as pfi.sim_pusht.  Every CEM candidate is executed in a copy of the simulator from the exact current
physical state, its final frame is rendered and encoded, and the installed planning cost scores it against the goal
latent.  oracle=state scores the candidates by the true distance to the goal instead.

Cube
- State: MuJoCo's integration state (time, qpos, qvel, act, warm start, ctrl, applied forces, mocap = the target marker)
  plus the pinch-site pose that the controller reads.  After mj_step the site pose lags qpos by one physics sub-step,
  and the next action is applied relative to that pose; with both copied, a re-simulated plan reproduces the
  environment bit for bit (checked in every run, see CubeCheckHook).
Reacher (task qpos_match)
- State: the integration state of the dm_control physics plus the target qpos of the task; the episode bookkeeping of
  dm_control is cleared before every candidate.  oracle=state scores by max_j |qpos_j - target_j|.
Rendering
- MuJoCo renders through EGL.  Use a GPU EGL device (MUJOCO_EGL_DEVICE_ID); software rendering is slow and its frames
  differ more from the frames of the data sets.

Simulation workers are forked processes (create the pool before CUDA is initialised and before any environment
renders); each keeps one environment and restores the full state before every candidate.
"""
from __future__ import annotations

import os
import time

import numpy as np

_ENV = None
KIND = "cube"
ENVS = {"cube": ("swm/OGBCube-v0", dict(env_type="single", ob_type="states", multiview=False, width=224, height=224,
                                        visualize_info=False, terminate_at_goal=True)),
        "reacher": ("swm/ReacherDMControl-v0", dict(task="qpos_match"))}
ENV_ID, ENV_KW = ENVS["cube"]


def configure(env_name):
    """Select the task from the eval's world.env_name (before the worker pool is forked)."""
    global KIND, ENV_ID, ENV_KW
    KIND = "reacher" if "Reacher" in str(env_name) else "cube"
    ENV_ID, ENV_KW = ENVS[KIND]
    return KIND


def supports(env_name):
    return "Cube" in str(env_name) or "Reacher" in str(env_name)


# ----------------------------------------------------------------------------------------------------------- simulator
def _make_env():
    import gymnasium as gym
    import stable_worldmodel  # noqa: F401  (registers the swm/ envs)
    env = gym.make(ENV_ID, render_mode="rgb_array", **ENV_KW).unwrapped
    env.reset(seed=0)
    return env


def _spec():
    import mujoco
    return mujoco.mjtState.mjSTATE_INTEGRATION


def _mj(env):
    """(MjModel, MjData) of the env."""
    if KIND == "reacher":
        ph = env.env.physics
        return ph.model.ptr, ph.data.ptr
    return env._model, env._data


def live_qpos(env):
    return _mj(env)[1].qpos


def phys_state(env):
    """Exact physical state.  Cube: (integration state, pinch-site position, pinch-site rotation, target block);
    Reacher: (integration state, target qpos)."""
    import mujoco
    if KIND == "reacher":
        m, d = _mj(env)
        s = np.empty(mujoco.mj_stateSize(m, _spec()))
        mujoco.mj_getState(m, d, s, _spec())
        tq = env.env.task.target_qpos
        return s, (None if tq is None else np.array(tq, np.float64))
    s = np.empty(mujoco.mj_stateSize(env._model, _spec()))
    mujoco.mj_getState(env._model, env._data, s, _spec())
    pid = env._pinch_site_id
    return s, env._data.site_xpos[pid].copy(), env._data.site_xmat[pid].copy(), int(getattr(env, "_target_block", 0))


def set_phys(env, p):
    import mujoco
    if KIND == "reacher":
        s, tq = p
        m, d = _mj(env)
        mujoco.mj_setState(m, d, np.asarray(s, np.float64), _spec())
        mujoco.mj_forward(m, d)
        env.env.task.target_qpos = None if tq is None else np.array(tq, np.float64)
        inner = env.env._env                 # dm_control control.Environment (under the action_scale wrapper)
        inner._reset_next_step = False
        inner._step_count = 0
        return
    s, sx, sm, tb = p
    mujoco.mj_setState(env._model, env._data, np.asarray(s, np.float64), _spec())
    mujoco.mj_forward(env._model, env._data)
    pid = env._pinch_site_id
    env._data.site_xpos[pid] = sx          # the (one sub-step old) pose set_control reads, as in the live env
    env._data.site_xmat[pid] = sm
    env._target_block = tb
    env._reset_next_step = False
    env._success = False
    env.pre_step()
    env.post_step()


def task_state(env):
    """Cube: (qpos (nq,), target position (3,)); Reacher: (qpos (nq,), target qpos (nq,))."""
    if KIND == "reacher":
        q = live_qpos(env).copy()
        tq = env.env.task.target_qpos
        return np.concatenate([q, np.full_like(q, np.nan) if tq is None else np.asarray(tq, np.float64)])
    return np.concatenate([env._data.qpos.copy(), env._data.mocap_pos[env._cube_target_mocap_ids[0]].copy()])


def _step(env, a):
    """One env step in the copy; Reacher: keep stepping past the task's termination (the eval would stop there)."""
    env.step(a)
    if KIND == "reacher":
        env.env._env._reset_next_step = False


def _simulate(job):
    """job = (phys, actions (n, T, A) env actions, render) -> states (n, nq + 3) after the last step, frames
    (n, R, R, 3) uint8 of the last step or None.  T == 0: the start state itself."""
    global _ENV
    if _ENV is None:
        _ENV = _make_env()
    env = _ENV
    phys, actions, render = job[:3]
    keep = int(job[3]) if len(job) > 3 else 0      # > 0: record every keep-th step -> states (n, K, .), frames (n, K, ...)
    actions = np.asarray(actions)                  # keep float32: the env computes (a + 1) * 0.5 in the action dtype
    n, T = actions.shape[:2]
    states, frames = [], []
    for i in range(n):
        set_phys(env, phys)
        st, fr = [], []
        for t in range(T):
            _step(env, actions[i, t])
            if keep and (t + 1) % keep == 0:
                st.append(task_state(env))
                if render:
                    fr.append(env.render())
        if keep:
            states.append(np.stack(st))
            if render:
                frames.append(np.stack(fr))
        else:
            states.append(task_state(env))
            if render:
                frames.append(env.render())
    return np.stack(states), (np.stack(frames) if render else None)


def _init_worker():
    global _ENV
    _ENV = _make_env()


class SimPoolCube:
    """Runs _simulate jobs split over `workers` forked processes (0: in this process)."""

    def __init__(self, workers=0):
        self.workers = int(workers)
        self.pool = None
        if self.workers > 0:
            import multiprocessing as mp
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
                os.environ.setdefault(k, "1")
            self.pool = mp.get_context("fork").Pool(self.workers, initializer=_init_worker)

    def run(self, phys, actions, render=False, keep=0):
        n = len(actions)
        if self.pool is None or n < 2:
            return _simulate((phys, actions, render, keep))
        chunks = [c for c in np.array_split(np.arange(n), min(self.workers, n)) if len(c)]
        res = self.pool.map(_simulate, [(phys, actions[c], render, keep) for c in chunks])
        states = np.concatenate([r[0] for r in res])
        frames = np.concatenate([r[1] for r in res]) if render else None
        return states, frames

    def close(self):
        if self.pool is not None:
            self.pool.terminate()
            self.pool = None


# ------------------------------------------------------------------------------------------------------------- helpers
def _qpos_of(info, b, nq):
    v = info["qpos"]
    x = v[b].reshape(-1, v.shape[-1])[-1]
    x = x.detach().double().cpu().numpy() if hasattr(x, "detach") else np.asarray(x, np.float64)
    assert x.shape[0] == nq, (x.shape, nq)
    return x


def env_actions(scaler, norm):
    """Normalised plan / candidates (..., A) -> the env actions the eval would execute: WorldModelPolicy casts the plan to
    float32 and applies the scaler's inverse_transform to it (float32 result).  Using the same path keeps the simulator
    copy bit-identical to the env (with float64 actions contact-rich plans drift apart)."""
    x = np.asarray(norm, np.float32)
    shp = x.shape
    return scaler.inverse_transform(x.reshape(-1, shp[-1])).reshape(shp)


def match_env(envs, qpos):
    """Index of the env whose current qpos is `qpos` (the solver only sees the replanning envs, not their indices)."""
    d = np.array([np.abs(live_qpos(e) - qpos).max() for e in envs])
    i = int(np.argmin(d))
    return i, float(d[i])


def cube_cost(states, nq, adr):
    """Distance (m) of the cube to its target; states = (n, nq + 3)."""
    return np.linalg.norm(states[:, adr:adr + 3] - states[:, nq:nq + 3], axis=1)


def task_cost(states, env0):
    """True distance to the task's goal from task_state rows (..., nq + k): Cube = cube-target distance (m);
    Reacher = max_j |qpos_j - target_j| (rad)."""
    states = np.asarray(states)
    nq = live_qpos(env0).shape[0]
    if KIND == "reacher":
        return np.abs(states[..., :nq] - states[..., nq:2 * nq]).max(-1)
    adr = int(env0._model.joint("object_joint_0").qposadr[0])
    return np.linalg.norm(states[..., adr:adr + 3] - states[..., nq:nq + 3], axis=-1)


# ------------------------------------------------------------------------------------------------------------- oracle
def install_oracle_cost_cube(model, world, process, plan_cfg, mode, sim, mix=0.0):
    """Replace model.get_cost: candidates are simulated from the true state instead of rolled out by the predictor.
    mix > 0: the returned cost is (1 - mix) * oracle cost + mix * the cost of the world model."""
    learned = model.get_cost if mix else None
    import torch
    from pfi.sim_pusht import _cur_pixels, encode_frames, goal_emb
    assert mode in ("latent", "state"), mode
    envs = [e.unwrapped for e in world.envs.envs]
    sc_a = process["action"]
    block = int(plan_cfg.action_block)
    stats = {"calls": 0, "candidates": 0, "sim_s": 0.0, "enc_s": 0.0, "match_max": 0.0, "render_check": None}
    model._oracle_stats = stats

    def get_cost(info, cand):
        B, S, H, _ = cand.shape
        dev = cand.device
        nq = live_qpos(envs[0]).shape[0]
        acts = env_actions(sc_a, cand.detach().float().cpu().numpy().reshape(B, S, H * block, -1))
        out = []
        for b in range(B):
            i, d = match_env(envs, _qpos_of(info, b, nq))
            stats["match_max"] = max(stats["match_max"], d)
            phys = phys_state(envs[i])
            t0 = time.time()
            states, frames = sim.run(phys, acts[b], mode == "latent")
            stats["sim_s"] += time.time() - t0
            if mode == "state":
                c = torch.as_tensor(task_cost(states, envs[0]), device=dev, dtype=torch.float32)
            else:
                t0 = time.time()
                ge = goal_emb(model, info, b)
                z = encode_frames(model, frames, dev)
                c = model.criterion({"predicted_emb": z[None, :, None, :], "goal_emb": ge})[0].float()
                stats["enc_s"] += time.time() - t0
            if stats["render_check"] is None:
                _, f0 = sim.run(phys, np.zeros((1, 0, acts.shape[-1])), True)
                x = encode_frames(model, f0, dev)
                y = model.encode({"pixels": _cur_pixels(info, b)[None, None].to(dev)})["emb"][:, 0]
                stats["render_check"] = float((x - y).norm())
                live = envs[i].render()
                stats["render_pixel_diff"] = float(np.abs(live.astype(np.int16) - f0[0].astype(np.int16)).mean())
                print(f"oracle render check: |emb(sim render) - emb(env obs)| = {stats['render_check']:.3g} "
                      f"(|emb| = {float(y.norm()):.3g}); pixel |live render - sim render| = {stats['render_pixel_diff']:.3g}; "
                      f"state match {d:.2g}", flush=True)
            out.append(c)
        stats["calls"] += 1
        stats["candidates"] += B * S
        oc = torch.stack(out)
        if learned is not None:
            lc = learned(info, cand).float()
            stats.setdefault("mix_l_sum", 0.0); stats.setdefault("mix_o_sum", 0.0)
            stats["mix_l_sum"] += float(lc.mean()); stats["mix_o_sum"] += float(oc.mean())
            oc = (1.0 - mix) * oc + mix * lc.to(oc.device)
        return oc

    model.get_cost = get_cost
    return stats


class CubeCheckHook:
    """Wraps solver.solve.  For every replanning env, re-simulates the executed part of its previous plan from the state
    recorded when it was planned and compares with the state the env actually reached (simulator check).
    audit=True: every chosen plan is also rolled out by the world model and executed in
    the simulator, block by block, so the predictor's error on the plans the planner actually picks can be measured."""

    def __init__(self, solver, world, process, plan_cfg, sim, model=None, audit=False, replay=None):
        self.solver, self.sim, self.model = solver, sim, model
        self.envs = [e.unwrapped for e in world.envs.envs]
        self.sc_a = process["action"]
        self.block = int(plan_cfg.action_block)
        self.R = int(plan_cfg.receding_horizon)
        self.prev = {}                      # env index -> (phys, raw actions executed (R*block, A))
        self.check = []                     # max |qpos(sim) - qpos(env)| per re-simulated plan
        self.audit = bool(audit) and model is not None
        self.replay = int(replay) if (replay is not None and model is not None) else None
        self.rows, self.nplan = [], {}
        self.clips = []                     # recording: start embedding, candidate env actions, true block embeddings
        self.last = {}                      # env index -> (candidates, costs) of the last cost call (CEM's last iteration)
        self.orig = solver.solve
        solver.solve = self.solve
        if self.replay is not None:
            orig_cost = model.get_cost
            nq = live_qpos(self.envs[0]).shape[0]

            def get_cost(info_dict, cand):
                c = orig_cost(info_dict, cand)
                for b in range(cand.shape[0]):
                    i, _ = match_env(self.envs, _qpos_of(info_dict, b, nq))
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
            print("cube check hook error:", e, flush=True)
        return out

    def after(self, info_dict, out):
        nq = live_qpos(self.envs[0]).shape[0]
        acts = out["actions"].detach().float().cpu().numpy()                  # (B, H, block * A), normalised
        for b in range(acts.shape[0]):
            i, _ = match_env(self.envs, _qpos_of(info_dict, b, nq))
            if i in self.prev:
                p0, a0 = self.prev.pop(i)
                st, _ = self.sim.run(p0, a0[None], False)
                self.check.append(float(np.abs(st[0, :nq] - live_qpos(self.envs[i])).max()))
            phys = phys_state(self.envs[i])
            a = env_actions(self.sc_a, acts[b, :self.R].reshape(self.R * self.block, -1))
            self.prev[i] = (phys, a)
            k = self.nplan.get(i, 0)
            self.nplan[i] = k + 1
            if self.audit:
                import torch
                with torch.no_grad():
                    raw = env_actions(self.sc_a, acts[b].reshape(-1, self.sc_a.mean_.shape[0]))
                    self.rows.append(self._audit(info_dict, b, i, k, out["actions"][b], raw, phys))
            if self.replay is not None and i in self.last:
                import torch
                with torch.no_grad():
                    self._record_segments(i, k, out["actions"][b], phys)

    def _record_segments(self, i, k, plan, phys):
        """The executed plan and the K lowest-cost candidates of CEM's last iteration, run in the simulator from the true
        state (the same float32 action path as the env), with the true embedding after every block
        (pfi.onpolicy segments -> pfi.finetune --emb2)."""
        import torch
        from pfi.sim_pusht import encode_frames
        cand, cost = self.last.pop(i)
        top = torch.argsort(cost)[:self.replay]
        seqs = torch.cat([plan[None].detach().float().cpu(), cand[top]], 0)        # (1 + K, H, block * A) normalised
        n, H = seqs.shape[:2]
        A = self.sc_a.mean_.shape[0]
        raw = env_actions(self.sc_a, seqs.numpy().reshape(n, H * self.block, A))   # (1 + K, H * block, A) float32
        dev = next(self.model.parameters()).device
        _, f0 = _simulate((phys, raw[:1, :0], True))                              # start frame (1, R, R, 3)
        _, fr = self.sim.run(phys, raw, True, self.block)                         # (1 + K, H, R, R, 3) after each block
        z0 = encode_frames(self.model, f0, dev)[0].float().cpu().numpy()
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

    def _audit(self, info, b, i, k, plan, raw, phys):
        """The chosen plan rolled out by the world model (its own cost and per-block embeddings) and executed in the
        simulator (true embeddings after every block, cube-target distance)."""
        import torch
        from pfi.sim_pusht import encode_frames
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
        H = plan.shape[0]
        states, frames = _simulate((phys, raw[None], True, self.block))       # in this process, one plan
        z = encode_frames(model, frames[0], dev)               # (H, D) true embeddings after each block
        if "predicted_emb" in ib:
            pe = ib["predicted_emb"][0, 0].float()             # (T_hist + H, D)
        else:                                                  # oracle planner : no world-model rollout;
            from pfi.sim_pusht import _cur_pixels        # "pred" = the simulated embeddings themselves
            z_cur = model.encode({"pixels": _cur_pixels(ib, 0)[None, None].to(dev)})["emb"][0].float()
            pe = torch.cat([z_cur, z.float()], 0)
        ge = ib["goal_emb"]
        true_cost = float(model.criterion({"predicted_emb": z[None, None, -1:, :], "goal_emb": ge})[0, 0])
        return {"env": i, "k": k, "plan": plan.float().cpu().numpy(), "z0": pe[-H - 1].cpu().numpy(),
                "pred": pe[-H:].cpu().numpy(), "true": z.float().cpu().numpy(),
                "goal_emb": ge.reshape(-1, ge.shape[-1])[-1].float().cpu().numpy(),
                "task_dist": task_cost(states[0], self.envs[0]), "pred_cost": pred_cost, "true_cost": true_cost}

    def summary(self):
        c = np.asarray(self.check)
        return {"n_plans": int(sum(self.nplan.values())), "sim_check_n": int(len(c)),
                "sim_check_qpos_max": float(c.max()) if len(c) else None,
                "sim_check_qpos_median": float(np.median(c)) if len(c) else None}

    def save(self, path, successes):
        if not self.rows:
            return None
        succ = np.asarray(successes, bool)
        arr = {key: np.stack([np.asarray(r[key]) for r in self.rows]) for key in self.rows[0]}
        arr["success"] = succ[arr["env"]]
        np.savez_compressed(path, **arr)
        pred, true, z0 = arr["pred"], arr["true"], arr["z0"]
        err = np.linalg.norm(pred - true, axis=-1)                       # (N, H)
        disp = np.linalg.norm(true - z0[:, None], axis=-1)
        rep = {"n": len(pred), "err_l2_by_block": err.mean(0).round(4).tolist(),
               "disp_l2_by_block": disp.mean(0).round(4).tolist(),
               "pred_cost_median": float(np.median(arr["pred_cost"])), "true_cost_median": float(np.median(arr["true_cost"])),
               "true_gt_pred": float((arr["true_cost"] > arr["pred_cost"]).mean())}
        for name, sel in (("success_eps", arr["success"]), ("failed_eps", ~arr["success"])):
            if sel.any():
                pc, tc = arr["pred_cost"][sel], arr["true_cost"][sel]
                rep[name] = {"n": int(sel.sum()), "pred_cost_median": float(np.median(pc)),
                             "true_cost_median": float(np.median(tc)), "true_gt_pred": float((tc > pc).mean()),
                             "err_l2_last": float(err[sel, -1].mean())}
        return rep
