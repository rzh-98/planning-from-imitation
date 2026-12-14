# Planning from Imitation: Slow Features and On-Policy Data for JEPA World Models

Zihao Ren, Shuyuan Zhu, Feiyu Chen, Yajun Qiu, Jinyu Qiu, Jiamu Hu, Zihao Wang, Wanmin Wu<br>
University of Electronic Science and Technology of China

Official code for the paper "Planning from Imitation: Slow Features and On-Policy Data for JEPA World Models".
It contains the method (imitation prior, slow-feature cost, on-policy refinement) and the evaluation protocol.
Checkpoints, data sets, simulators, and the CEM solver are those of the public LeWM release and are used unchanged.

## Contents

| Paper | File | Content |
| --- | --- | --- |
| Sec. 3.1 | `pfi/evaluate.py`, `pfi/configs/eval/` | Goal-reaching evaluation in the five start-goal settings |
| Sec. 3.4 | `pfi/sim_pusht.py`, `pfi/sim_mujoco.py`, `pfi/sim_tworoom.py` | Simulator copies: oracle predictor, audit of the selected plans (Fig. 4) |
| Sec. 4.1 | `pfi/prior.py` | Imitation prior (Eq. 1), its training, and its use as the initial CEM mean |
| Sec. 4.2 | `pfi/sfa.py` | Slow-feature basis (Eq. 2) and cost (Eq. 3) |
| Sec. 4.3 | `pfi/onpolicy.py`, `pfi/finetune.py`, `pfi/embed.py` | On-policy segments, predictor fine-tuning, data for the distilled prior |
| Sec. 4.3 | `scripts/run_rounds.py` | All rounds of one task, then the evaluation of Ours |
| | `pfi/models.py`, `pfi/bn.py` | Model loading, frame encoding, BatchNorm statistics |

The package has 13 Python files with about 2,500 lines.

## Setup

1. Install the packages of `requirements.txt` (Python 3.10).
2. Set `STABLEWM_HOME` to the folder of `stable-worldmodel`.
3. Put the LeWM data sets into `$STABLEWM_HOME/datasets/`: `pusht_expert_train.h5`, `tworoom.h5`,
   `ogbench/cube_single_expert.h5`, `dmc/reacher_random.h5`.
4. Run all commands from this folder, or add it to `PYTHONPATH`.

The official LeWM checkpoints are loaded by name: `quentinll/lewm-pusht`, `quentinll/lewm-tworooms`,
`quentinll/lewm-cube`, `quentinll/lewm-reacher`.
If a data set has another name, pass `eval.dataset_name=<name>` to `pfi.evaluate` and `--dataset <name>` to `scripts/run_rounds.py`.
The MuJoCo tasks render through EGL; set `MUJOCO_EGL_DEVICE_ID` to the GPU index.

## Evaluation

The planner is CEM with 300 samples, 30 iterations, and 30 elites, as in LeWM.
A plan has 5 action blocks of 5 environment steps, and all 25 steps are executed before replanning.
Every run evaluates 50 episodes; the paper uses seeds 1-10.

The five settings are set by three options (T = 25, or 50 on PushT):

| Setting | `eval.goal_offset_steps` | `eval.eval_budget` | Extra option |
| --- | --- | --- | --- |
| Off. | T | 2T | |
| P3 | T | 2T + 3 | `start_noise=3` |
| P10 | T | 2T + 10 | `start_noise=10` |
| Cross | T | 100 (PushT: 200) | `goal_mode=cross` |
| Far | 2T (PushT: 75) | 4T (PushT: 150) | |

Commands for PushT, setting Off.:

```bash
S="--config-name=pusht.yaml eval.goal_offset_steps=50 eval.eval_budget=100 seed=1"

# LeWM: official predictor, latent L2
python -m pfi.evaluate $S policy=quentinll/lewm-pusht out_dir=out/lewm

# slow-feature cost with the official predictor
python -m pfi.evaluate $S policy=quentinll/lewm-pusht cost=sfa sfa_cache=out/sfa_frames.npz out_dir=out/sfa

# imitation: the prior mean is executed without search
python -m pfi.evaluate $S policy=quentinll/lewm-pusht prior=out/prior/0 prior_only=true out_dir=out/imitation

# Ours: predictor P_K, prior pi_K, slow-feature cost
python -m pfi.evaluate $S policy=out/predictor/9 prior=out/prior/9 cost=sfa sfa_cache=out/sfa_frames.npz out_dir=out/ours
```

Each run writes `<task>_results.txt` (success rate and per-episode outcomes) and `episodes.json` (the evaluated starts and goals).
The first run with `cost=sfa` encodes 20,000 training frames and stores them in `sfa_cache`.

## Imitation prior (Sec. 4.1)

```bash
# latents of all training frames (once per task)
python -m pfi.embed --model quentinll/lewm-pusht --h5 $STABLEWM_HOME/datasets/pusht_expert_train.h5 --out out/emb.npy

# prior pi_0: hindsight goals up to 75 steps on PushT, 50 on the other tasks
python -m pfi.prior --emb out/emb.npy --data $STABLEWM_HOME/datasets/pusht_expert_train.h5 --kmax 75 --out out/prior/0
```

## On-policy refinement (Sec. 4.3)

`scripts/run_rounds.py` runs all rounds of one task and then evaluates Ours in the five settings on seeds 1-10.

```bash
python scripts/run_rounds.py --env pusht --work out            # 9 rounds; tworoom, cube, reacher: 3 rounds
python scripts/run_rounds.py --env pusht --work out --dry_run  # print the commands only
```

One round consists of four steps:

```bash
# 1. run the current planner on collection seeds and store the executed plan segments
python -m pfi.evaluate --config-name=pusht.yaml policy=<P_k> prior=<pi_k> cost=sfa sfa_cache=out/sfa_frames.npz \
    eval.goal_offset_steps=50 eval.eval_budget=100 seed=101 record=true replay=8 out_dir=out/collect/r1_off_s101

# 2. build the two data sets from all rounds so far
python -m pfi.onpolicy segments     --inputs "out/collect/*/onpolicy.npz" --out out/data/segments1
python -m pfi.onpolicy trajectories --inputs "out/collect/*/onpolicy.npz" --out out/data/trajectories1

# 3. fine-tune the predictor from the official one; 25% of every batch comes from the segments
python -m pfi.finetune --init quentinll/lewm-pusht --emb out/emb.npy --data $STABLEWM_HOME/datasets/pusht_expert_train.h5 \
    --emb2 out/data/segments1/emb.npy --data2 out/data/segments1/meta.h5 --mix2 0.25 --lr 2e-4 --epochs 2 \
    --emb_half 1 --out out/predictor/1

# 4. distilled prior: equal parts training trajectories and executed planner trajectories
python -m pfi.prior --emb out/emb.npy --data $STABLEWM_HOME/datasets/pusht_expert_train.h5 --kmax 75 \
    --emb2 out/data/trajectories1/emb.npy --data2 out/data/trajectories1/meta.h5 --mix2 0.5 --kmax2 200 --out out/prior/1
```

`replay=8` is the setting of the reported runs: 8 further CEM candidates per replanning step are replayed from the true state.
`replay=0` stores the executed segments only and gives an equally good planner on PushT (supplementary material of the paper, "On-policy rounds without replay").
Recording uses a copy of the simulator to render the frame after each action block; planning does not use the copy.

## Oracle predictor and audit (Sec. 3.4)

```bash
# oracle predictor: every CEM candidate is executed in a copy of the simulator, same cost and same search
python -m pfi.evaluate $S policy=quentinll/lewm-pusht cost=sfa sfa_cache=out/sfa_frames.npz oracle=latent out_dir=out/oracle

# audit: predicted and true latents of every selected plan -> audit.npz
python -m pfi.evaluate $S policy=quentinll/lewm-pusht prior=out/prior/0 cost=sfa sfa_cache=out/sfa_frames.npz audit=true out_dir=out/audit
```

## Not included

- The baselines: temporal-distance head, data-graph cost, pessimistic ensemble, TD-JEPA head, DINO-WM. The supplementary material of the paper gives their settings.
- The analysis and figure scripts.
- The training of LeWM itself; all experiments start from the official checkpoints.

## Checks

This code is a reduced copy of the original code that produced the reported results.
We ran both versions with the same checkpoints and seeds.

- Evaluation: on the default PushT evaluation (seed 42, 50 episodes), latent L2, the slow-feature cost, imitation, and
  Ours have the same per-episode outcomes as with the original code.
  Two runs of the same code can differ in single PushT episodes, with either version.
- Recording (`record=true replay=8`): the stored actions are identical on PushT, TwoRoom, Cube, and Reacher.
- Oracle predictor and audit: short oracle runs on PushT and TwoRoom give the same outcomes.
  The Reacher audit file is identical, and on PushT the first plan of every episode is identical.
- `pfi.onpolicy`, `pfi.finetune`, `pfi.prior`, and `pfi.embed` give bit-identical data sets, weights, and latents.
- `pfi.sfa.load_frames` selects the same frames as the frame sets of the reported runs.
  Re-encoding them changes the slow-feature cost by less than 1%.

## License

This code is released under the MIT License (`LICENSE`).
`pfi/evaluate.py` and `pfi/configs/eval/` are based on the evaluation script and configs of LeWM (MIT License).
`LICENSE_NOTICES.md` contains the notice.
