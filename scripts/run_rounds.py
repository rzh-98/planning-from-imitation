"""The on-policy rounds of Planning from Imitation (Sec. 4.3 of the paper), as one sequential script.

Round k+1 runs the current planner (predictor P_k, prior pi_k, slow-feature cost) on collection seeds, stores the
executed plan segments, fine-tunes P_{k+1} from the official predictor, and trains the distilled prior pi_{k+1}.
After the last round the planner is evaluated in the five start-goal settings on seeds 1-10.

  python scripts/run_rounds.py --env pusht --work <dir>            # the reported runs (8 replayed candidates per step)
  python scripts/run_rounds.py --env pusht --work <dir> --replay 0 # executed segments only (supplementary material)
  python scripts/run_rounds.py --env pusht --work <dir> --dry_run  # print the commands

Requires $STABLEWM_HOME with the data set of the task.  Every step skips work that is done.  The collection runs of one
round are independent of each other and can be run in parallel.
"""
import argparse
import glob
import os
import subprocess
import sys

OTHER = {r: [("off", 7), ("p3", 7), ("cross", 6)] for r in (1, 2, 3)}
# rounds: round -> [(setting, number of collection runs of 50 episodes)];  off / far: goal offset T of Off. and Far
# kmax / kmax2: largest hindsight-goal offset on the training trajectories / on the planner trajectories
ENVS = {
    "pusht": dict(config="pusht.yaml", official="quentinll/lewm-pusht", dataset="pusht_expert_train", off=50, far=75,
                  cross_budget=200, kmax=75, kmax2=200, distill_from=4,
                  rounds={1: [("off", 20)], 2: [("off", 10), ("cross", 10)], 3: [("cross", 20)],
                          4: [("cross", 10), ("p3", 10)], 5: [("off", 7), ("p3", 7), ("cross", 6)],
                          6: [("off", 10), ("p3", 10)], 7: [("off", 10), ("cross", 10), ("p3", 10)],
                          8: [("off", 10), ("cross", 10), ("p3", 10)], 9: [("off", 10), ("cross", 10), ("p3", 10)]}),
    "tworoom": dict(config="tworoom.yaml", official="quentinll/lewm-tworooms", dataset="tworoom", off=25, far=50,
                    cross_budget=100, kmax=50, kmax2=100, distill_from=1, rounds=OTHER),
    "cube": dict(config="cube.yaml", official="quentinll/lewm-cube", dataset="ogbench/cube_single_expert", off=25, far=50,
                 cross_budget=100, kmax=50, kmax2=100, distill_from=1, rounds=OTHER),
    "reacher": dict(config="reacher.yaml", official="quentinll/lewm-reacher", dataset="dmc/reacher_random", off=25, far=50,
                    cross_budget=100, kmax=50, kmax2=100, distill_from=1, rounds=OTHER),
}


def settings(E):
    """setting -> (goal offset T, budget, extra options), Sec. 3.1."""
    o, f = E["off"], E["far"]
    return {"off": (o, 2 * o, ""), "p3": (o, 2 * o + 3, "start_noise=3"), "p10": (o, 2 * o + 10, "start_noise=10"),
            "cross": (o, E["cross_budget"], "goal_mode=cross"), "far": (f, 2 * f, "")}


DRY_RUN = False


def sh(cmd, done):
    """Run a command unless its output exists."""
    if glob.glob(done):
        return
    print("+", cmd, flush=True)
    if not DRY_RUN:
        subprocess.run(cmd, shell=True, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="pusht", choices=sorted(ENVS))
    ap.add_argument("--work", required=True)
    ap.add_argument("--replay", type=int, default=8, help="replayed CEM candidates per replanning step (0: none)")
    ap.add_argument("--dataset", default=None, help="name of the data set under $STABLEWM_HOME/datasets (default: as released)")
    ap.add_argument("--dry_run", action="store_true", help="print the commands without running them")
    args = ap.parse_args()
    global DRY_RUN
    DRY_RUN = args.dry_run
    E = ENVS[args.env]
    W = os.path.abspath(args.work)
    py = sys.executable
    dataset = args.dataset or E["dataset"]
    h5 = os.path.join(os.environ["STABLEWM_HOME"], "datasets", dataset + ".h5")
    emb, cache, prior0 = f"{W}/emb.npy", f"{W}/sfa_frames.npz", f"{W}/prior/0"
    S = settings(E)

    def evaluate(out, seed, setting, policy, prior, extra=""):
        offset, budget, opts = S[setting]
        sh(f"{py} -m pfi.evaluate --config-name={E['config']} eval.dataset_name={dataset} policy={policy} prior={prior} "
           f"cost=sfa sfa_cache={cache} eval.goal_offset_steps={offset} eval.eval_budget={budget} seed={seed} {opts} {extra} "
           f"out_dir={out} hydra.run.dir={out}/hydra", f"{out}/*_results.txt")

    # latents of all training frames (fixed targets) and the prior pi_0 (Sec. 4.1)
    sh(f"{py} -m pfi.embed --model {E['official']} --h5 {h5} --out {emb}", emb)
    sh(f"{py} -m pfi.prior --emb {emb} --data {h5} --out {prior0} --kmin 5 --kmax {E['kmax']}", f"{prior0}/DONE")

    policy, prior, seed = E["official"], prior0, 101     # collection seeds are disjoint from the evaluation seeds 1-10
    for r, plan in E["rounds"].items():
        for setting, n in plan:
            for _ in range(n):
                evaluate(f"{W}/collect/r{r}_{setting}_s{seed}", seed, setting, policy, prior, f"record=true replay={args.replay}")
                seed += 1
        runs = " ".join(f'"{W}/collect/r{k}_*/onpolicy.npz"' for k in range(1, r + 1))     # D_r: all rounds so far
        sh(f"{py} -m pfi.onpolicy segments --inputs {runs} --block 5 --out {W}/data/segments{r}",
           f"{W}/data/segments{r}/meta.h5")
        sh(f"{py} -m pfi.onpolicy trajectories --inputs {runs} --block 5 --out {W}/data/trajectories{r}",
           f"{W}/data/trajectories{r}/meta.h5")
        # predictor P_r: fine-tuned from the official predictor, 25% of every batch from D_r
        sh(f"{py} -m pfi.finetune --init {E['official']} --emb {emb} --data {h5} --emb2 {W}/data/segments{r}/emb.npy "
           f"--data2 {W}/data/segments{r}/meta.h5 --stride2 5 --mix2 0.25 --lr 2e-4 --epochs 2 --emb_half 1 "
           f"--out {W}/predictor/{r}", f"{W}/predictor/{r}/DONE")
        policy = f"{W}/predictor/{r}"
        if r >= E["distill_from"]:  # distilled prior pi_r: equal parts training trajectories and executed planner trajectories
            sh(f"{py} -m pfi.prior --emb {emb} --data {h5} --out {W}/prior/{r} --kmin 5 --kmax {E['kmax']} "
               f"--emb2 {W}/data/trajectories{r}/emb.npy --data2 {W}/data/trajectories{r}/meta.h5 --mix2 0.5 --stride2 5 "
               f"--kmax2 {E['kmax2']}", f"{W}/prior/{r}/DONE")
            prior = f"{W}/prior/{r}"

    for setting in ("off", "p3", "p10", "cross", "far"):            # final planner: Ours
        for s in range(1, 11):
            evaluate(f"{W}/eval/{setting}_s{s}", s, setting, policy, prior)


if __name__ == "__main__":
    main()
