"""On-policy data from the planner's own runs (Sec. 4.3 of the paper).

pfi.evaluate record=true writes onpolicy.npz: for every replanning step the start latent z0, the H action blocks of
the executed plan and the true latents after every block.  With replay=K the file also holds K replayed candidates per
step in the same layout (`chosen` marks the executed plan).

  python -m pfi.onpolicy segments     --inputs '<runs>/*/onpolicy.npz' --block 5 --out <dir>
      all stored segments (z0, a_1:H, z_1:H) as a second data set for the predictor (pfi.finetune --emb2 / --data2);
      --executed_only 1 drops replayed candidates
  python -m pfi.onpolicy trajectories --inputs '<runs>/*/onpolicy.npz' --block 5 --out <dir>
      consecutive executed segments of one episode joined into trajectories, as a second data set for the distilled
      prior (pfi.prior --emb2 / --data2)

Both write emb.npy (latents at the action-block boundaries, other rows unused) and meta.h5 (action, ep_len, ep_offset).
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np


def load(patterns):
    files = sorted(set(sum([glob.glob(p) for p in patterns], [])))
    return files, [dict(np.load(f)) for f in files]


def write(out, emb_rows, act_rows, lens, D, A, block, report):
    """emb_rows / act_rows: per trajectory, the latents at block boundaries and the actions of every step."""
    import h5py
    n = int(lens.sum())
    off = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    os.makedirs(out, exist_ok=True)
    emb = np.lib.format.open_memmap(os.path.join(out, "emb.npy"), mode="w+", dtype=np.float32, shape=(n, D))
    act = np.full((n, A), np.nan, np.float32)
    for zb, a, o, L in zip(emb_rows, act_rows, off, lens):
        emb[o:o + L:block] = zb
        act[o:o + L - 1] = a
    emb.flush()
    with h5py.File(os.path.join(out, "meta.h5"), "w") as f:
        f["action"] = act
        f["ep_len"] = lens
        f["ep_offset"] = off
    json.dump(report, open(os.path.join(out, "onpolicy.json"), "w"), indent=1)
    print(json.dumps(report), flush=True)


def segments(args):
    files, parts = load(args.inputs)
    d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    if args.executed_only:
        d = {k: v[d["chosen"]] for k, v in d.items()}
    n, H, D = d["z"].shape
    T, A = d["act"].shape[1], d["act"].shape[2]
    assert T == H * args.block, (T, H, args.block)
    zb = [np.concatenate([d["z0"][c][None], d["z"][c]], 0) for c in range(n)]
    write(args.out, zb, [d["act"][c] for c in range(n)], np.full(n, T + 1, np.int64), D, A, args.block,
          {"files": len(files), "segments": int(n), "executed": int(d["chosen"].sum()), "rows": int(n * (T + 1)),
           "H": int(H), "block": args.block})


def chains(d, max_gap):
    """[(latents at block boundaries (n * H + 1, D), actions (n * H * block, A))] of the executed plans of one file:
    consecutive replanning steps of one environment whose end and start latents agree."""
    ch = d["chosen"]
    env, k, z0, z, act = d["env"][ch], d["k"][ch], d["z0"][ch], d["z"][ch], d["act"][ch]
    o = np.lexsort((k, env))
    env, k, z0, z, act = env[o], k[o], z0[o], z[o], act[o]
    out, cur = [], []
    for i in range(len(env)):
        if cur:
            j = cur[-1]
            if env[i] != env[j] or k[i] != k[j] + 1 or np.linalg.norm(z0[i] - z[j, -1]) > max_gap:
                out.append(cur)
                cur = []
        cur.append(i)
    if cur:
        out.append(cur)
    return [(np.concatenate([z0[c[0]][None]] + [z[i] for i in c], 0), np.concatenate([act[i] for i in c], 0)) for c in out]


def trajectories(args):
    files, parts = load(args.inputs)
    trajs = sum([chains(p, args.max_gap) for p in parts], [])
    D, A = trajs[0][0].shape[1], trajs[0][1].shape[1]
    for zb, a in trajs:
        assert len(a) == (len(zb) - 1) * args.block, (len(a), len(zb), args.block)
    lens = np.array([len(a) + 1 for _, a in trajs], np.int64)
    write(args.out, [zb for zb, _ in trajs], [a for _, a in trajs], lens, D, A, args.block,
          {"files": len(files), "trajectories": len(trajs), "rows": int(lens.sum()), "steps_mean": float((lens - 1).mean()),
           "steps_max": int((lens - 1).max()), "block": args.block, "max_gap": args.max_gap})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["segments", "trajectories"])
    ap.add_argument("--inputs", nargs="+", required=True, help="onpolicy.npz files (globs allowed)")
    ap.add_argument("--block", type=int, default=5)
    ap.add_argument("--executed_only", type=int, default=0, help="segments: 1 = drop replayed candidates")
    ap.add_argument("--max_gap", type=float, default=2.0, help="trajectories: largest latent gap between two joined segments")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    (segments if args.mode == "segments" else trajectories)(args)


if __name__ == "__main__":
    main()
