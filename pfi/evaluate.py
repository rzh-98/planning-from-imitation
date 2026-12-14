"""Goal-reaching evaluation of a LeWM world model with CEM planning, in the five start-goal settings of the paper.

Based on the evaluation script of LeWM (le-wm, eval.py, MIT License; see LICENSE_NOTICES.md).  Unchanged: data set
statistics, the draw of the evaluation episodes from the seed, the CEM solver and its settings.  Added options:

  cost=l2|sfa            latent L2 (LeWM) or the slow-feature cost (pfi.sfa); sfa_beta, sfa_frames, sfa_cache
  prior=<dir>            imitation prior (pfi.prior) as the initial CEM mean; prior_only=true executes it without search
  start_noise=N          the first N steps of every episode are uniform random actions (settings P3, P10)
  goal_mode=cross        every episode receives the goal of another evaluated episode (setting Cross)
  eval.goal_offset_steps, eval.eval_budget   goal offset T and budget (settings Off and Far)
  record=true            store the executed plan segments of every replanning step in onpolicy.npz (pfi.onpolicy);
                         replay=K also replays the K lowest-cost CEM candidates from the true state and stores them
  oracle=latent          oracle predictor: every CEM candidate is executed in a copy of the simulator
  audit=true             store predicted and true latents of every selected plan in audit.npz (PushT, Cube, Reacher)

Example (Ours on PushT, official goals):
  python -m pfi.evaluate --config-name=pusht.yaml policy=<predictor dir> prior=<prior dir> cost=sfa \
      eval.goal_offset_steps=50 eval.eval_budget=100 seed=1 out_dir=<dir>
"""
import os

os.environ["MUJOCO_GL"] = "egl"

import json
import time
from pathlib import Path

import hydra
import numpy as np
import stable_pretraining as spt
import stable_worldmodel as swm
import torch
from omegaconf import DictConfig, OmegaConf
from sklearn import preprocessing
from torchvision.transforms import v2 as transforms


def img_transform(cfg):
    return transforms.Compose([
        transforms.ToImage(),
        transforms.ToDtype(torch.float32, scale=True),
        transforms.Normalize(**spt.data.dataset_stats.ImageNet),
        transforms.Resize(size=cfg.eval.img_size),
    ])


def install_start_noise(policy, n_steps, seed):
    """The first n_steps environment steps of every episode execute uniform random actions from the action box (a fixed
    generator per seed); then the policy acts from the state that was reached.  Use eval_budget = budget + n_steps."""
    rng = np.random.default_rng(10_000 + int(seed))
    orig = policy.get_action
    state = {"calls": 0}

    def get_action(info_dict, **kw):
        if state["calls"] < n_steps:
            state["calls"] += 1
            space = policy.env.action_space
            low, high = np.broadcast_to(space.low, space.shape), np.broadcast_to(space.high, space.shape)
            return rng.uniform(low, high).astype(np.float32)
        return orig(info_dict, **kw)

    policy.get_action = get_action


def install_cross_goals(n_episodes, seed):
    """Episode i keeps its start and receives the goal frame and goal state of episode perm[i], a random derangement of
    the evaluated episodes: no episode keeps its own goal."""
    import stable_worldmodel.world.world as W
    p = np.random.default_rng(int(seed) + 777).permutation(n_episodes)
    perm = np.empty_like(p)
    perm[p] = np.roll(p, 1)                      # one cycle through a random order: no episode keeps its own goal
    orig = W._extract_init_goal

    def extract(dataset, episodes_idx, start_steps, goal_offset):
        init, goal, vids = orig(dataset, episodes_idx, start_steps, goal_offset)
        return init, {k: v[perm] for k, v in goal.items()}, vids

    W._extract_init_goal = extract
    return perm


def get_episodes_length(dataset, episodes):
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    episode_idx = np.asarray(dataset.get_col_data(col_name))
    step_idx = np.asarray(dataset.get_col_data("step_idx")).astype(np.int64)
    uniq, inv = np.unique(episode_idx, return_inverse=True)
    last = np.full(len(uniq), -1, dtype=np.int64)
    np.maximum.at(last, inv, step_idx)
    pos = np.searchsorted(uniq, np.asarray(episodes))
    assert np.all(uniq[pos] == np.asarray(episodes))
    return last[pos] + 1


@hydra.main(version_base=None, config_path="./configs/eval", config_name="pusht")
def run(cfg: DictConfig):
    assert cfg.plan_config.horizon * cfg.plan_config.action_block <= cfg.eval.eval_budget, \
        "planning horizon must not exceed eval_budget"
    dev = str(cfg.get("device", "cuda"))
    oracle = str(cfg.get("oracle", "none"))
    record, audit = bool(cfg.get("record", False)), bool(cfg.get("audit", False))
    assert not (audit and oracle != "none"), "audit=true needs the world model's own rollout (oracle=none)"
    assert not (audit and record), "audit=true and record=true are separate runs (the audit's cost call would replace " \
                                   "the CEM candidates kept for the replay)"

    # simulator copies for the oracle predictor, the audit and the recording (created before CUDA is initialised)
    sim, kind = None, None
    if oracle != "none" or record or audit:
        from pfi import sim_mujoco, sim_tworoom
        if sim_tworoom.supports(cfg.world.env_name):
            kind = "tworoom"
            assert not audit and not (oracle != "none" and record), "TwoRoom: no audit; oracle and record are separate runs"
            sim = sim_tworoom.NoPool()
        elif sim_mujoco.supports(cfg.world.env_name):
            kind = "mujoco"
            sim_mujoco.configure(cfg.world.env_name)
            sim = sim_mujoco.SimPoolCube(int(cfg.get("oracle_workers", 12)) if oracle != "none" else 0)
        else:
            kind = "pusht"
            from pfi.sim_pusht import SimPool
            sim = SimPool(int(cfg.get("oracle_workers", 12)) if oracle != "none" else 0)

    cfg.world.max_episode_steps = 2 * cfg.eval.eval_budget
    world = swm.World(**cfg.world, image_shape=(224, 224))
    transform = {"pixels": img_transform(cfg), "goal": img_transform(cfg)}

    dataset = swm.data.HDF5Dataset(cfg.eval.dataset_name, keys_to_cache=cfg.dataset.keys_to_cache,
                                   cache_dir=Path(cfg.cache_dir or swm.data.utils.get_cache_dir()))
    col_name = "episode_idx" if "episode_idx" in dataset.column_names else "ep_idx"
    ep_indices, _ = np.unique(dataset.get_col_data(col_name), return_index=True)

    process = {}                                                  # per-column normalisers of the data set
    for col in cfg.dataset.keys_to_cache:
        if col == "pixels":
            continue
        processor = preprocessing.StandardScaler()
        col_data = dataset.get_col_data(col)
        processor.fit(col_data[~np.isnan(col_data).any(axis=1)])
        process[col] = processor
        if col != "action":
            process[f"goal_{col}"] = process[col]

    # -- world model, cost, prior, planner
    model = swm.wm.utils.load_pretrained(cfg.policy).to(dev).eval()
    model.requires_grad_(False)
    model.interpolate_pos_encoding = True
    if cfg.get("cost", "l2") == "sfa":
        from pfi.sfa import SlowBasis, install_sfa_cost, load_frames
        stride = int(cfg.plan_config.action_block)
        h5 = str(Path(swm.data.utils.get_cache_dir(), "datasets", cfg.eval.dataset_name + ".h5"))
        Z, ep, step = load_frames(model, h5, n_frames=int(cfg.get("sfa_frames", 20000)), stride=stride, device=dev,
                                  cache=cfg.get("sfa_cache", None))
        basis = SlowBasis(Z, ep, step, stride)
        install_sfa_cost(model, basis.projector(float(cfg.get("sfa_beta", 2.0)), device=dev))
        print(f"slow-feature cost: beta={cfg.get('sfa_beta', 2.0)}, {len(Z)} frames, {basis.n_pairs} pairs, "
              f"slowness[:4]={[round(v, 4) for v in basis.lam[:4].tolist()]}", flush=True)
    config = swm.PlanConfig(**cfg.plan_config)
    solver = hydra.utils.instantiate(cfg.solver, model=model)
    if oracle != "none":
        if kind == "mujoco":
            from pfi.sim_mujoco import install_oracle_cost_cube as install_oracle_cost
        elif kind == "tworoom":
            from pfi.sim_tworoom import install_oracle_cost_tworoom as install_oracle_cost
        else:
            from pfi.sim_pusht import install_oracle_cost
        install_oracle_cost(model, world, process, cfg.plan_config, oracle, sim)
        print(f"oracle predictor: {oracle} cost, {sim.workers} simulator workers", flush=True)
    if cfg.get("prior", None):
        from pfi.prior import install_prior
        install_prior(model, solver, process, cfg.plan_config, cfg.prior, only=bool(cfg.get("prior_only", False)), device=dev)
        print(f"prior {cfg.prior}: {'executed without search' if cfg.get('prior_only', False) else 'initial CEM mean'}", flush=True)
    hook = None
    if sim is not None:
        # The hook follows every replanning step in the simulator copy.  With record it keeps the executed plan with the
        # true latents after each action block, and the same for `replay` further candidates; with audit it keeps the
        # predicted and true latents of the selected plan.
        replay = int(cfg.get("replay", 0)) if (record and oracle == "none") else None
        if kind == "tworoom":
            from pfi.sim_tworoom import TwoRoomHook
            hook = TwoRoomHook(solver, world, process, cfg.plan_config, model=model, replay=replay)
        elif kind == "mujoco":
            from pfi.sim_mujoco import CubeCheckHook
            hook = CubeCheckHook(solver, world, process, cfg.plan_config, sim, model=model, audit=audit, replay=replay)
        else:
            from pfi.sim_pusht import PlanHook
            hook = PlanHook(solver, model, world, process, cfg.plan_config, sim, audit=audit, replay=replay)
    policy = swm.policy.WorldModelPolicy(solver=solver, config=config, process=process, transform=transform)

    # -- evaluation episodes: starts drawn from the data set with the seed, as in LeWM
    episode_len = get_episodes_length(dataset, ep_indices)
    max_start_idx = episode_len - cfg.eval.goal_offset_steps - 1
    max_start_idx_dict = {ep_id: max_start_idx[i] for i, ep_id in enumerate(ep_indices)}
    max_start_per_row = np.array([max_start_idx_dict[ep_id] for ep_id in dataset.get_col_data(col_name)])
    valid_indices = np.nonzero(dataset.get_col_data("step_idx") <= max_start_per_row)[0]
    g = np.random.default_rng(cfg.seed)
    rows = g.choice(len(valid_indices) - 1, size=cfg.eval.num_eval, replace=False)
    rows = np.sort(valid_indices[rows])
    eval_episodes = dataset.get_row_data(rows)[col_name]
    eval_start_idx = dataset.get_row_data(rows)["step_idx"]
    if len(eval_episodes) < cfg.eval.num_eval:
        raise ValueError("Not enough episodes with sufficient length for evaluation.")

    world.set_policy(policy)
    if int(cfg.get("start_noise", 0)):
        install_start_noise(policy, int(cfg.start_noise), int(cfg.seed))
    goal_perm = np.arange(len(eval_episodes))
    if str(cfg.get("goal_mode", "same")) == "cross":
        goal_perm = install_cross_goals(len(eval_episodes), cfg.seed)

    out = Path(cfg.get("out_dir") or os.getcwd())
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"rows": [int(x) for x in rows], "episodes": [int(x) for x in eval_episodes],
               "start_steps": [int(x) for x in eval_start_idx], "goal_offset": int(cfg.eval.goal_offset_steps),
               "goal_perm": [int(x) for x in goal_perm]}, open(out / "episodes.json", "w"))

    start_time = time.time()
    metrics = world.evaluate(
        dataset=dataset,
        start_steps=eval_start_idx.tolist(),
        goal_offset=cfg.eval.goal_offset_steps,
        eval_budget=cfg.eval.eval_budget,
        episodes_idx=eval_episodes.tolist(),
        callables=OmegaConf.to_container(cfg.eval.get("callables"), resolve=True),
        video=out if cfg.get("video", False) else None,
    )
    end_time = time.time()
    print(metrics)
    if hook is not None:
        rep = dict(hook.summary())
        if hook.audit:
            rep["audit"] = hook.save(out / "audit.npz", metrics["episode_successes"])
        if hook.replay is not None:
            rep["onpolicy"] = hook.save_clips(out / "onpolicy.npz")
        json.dump(rep, open(out / "simulator.json", "w"), indent=1, default=float)
        print("simulator copy:", json.dumps(rep, default=float), flush=True)
        sim.close()

    with (out / cfg.output.filename).open("a") as f:
        f.write("\n==== CONFIG ====\n")
        f.write(OmegaConf.to_yaml(cfg))
        f.write("\n==== RESULTS ====\n")
        f.write(f"metrics: {metrics}\n")
        f.write(f"evaluation_time: {end_time - start_time} seconds\n")


if __name__ == "__main__":
    run()
