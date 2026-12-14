"""Fine-tune the predictor of a LeWM model on cached latents (Sec. 4.3 of the paper).

The encoder stays frozen, so the training targets are fixed: the latents of every frame, computed once by pfi.embed.
Only the predictor side (predictor, action encoder, prediction head) is trained, with the prediction loss of LeWM: the
squared error between the predicted next latent and the latent of the next frame.  A second data set holds the
planner's executed plan segments (pfi.onpolicy segments); a fraction --mix2 of every batch comes from it.

  python -m pfi.finetune --init quentinll/lewm-pusht --emb Z.npy --data <dataset>.h5 \
      --emb2 <segments>/emb.npy --data2 <segments>/meta.h5 --stride2 5 --mix2 0.25 --lr 2e-4 --epochs 2 --out <dir>

The output folder (config.json + weights.pt, the full model) loads like an official checkpoint (pfi.evaluate policy=<dir>).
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

from pfi.bn import precise_bn
from pfi.models import load_model


def resolve_config(name: str) -> dict:
    from stable_worldmodel.wm import utils as U
    cache_dir = U.get_cache_dir(None, sub_folder="checkpoints")
    _, cfg = U._resolve(name, cache_dir)
    return cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init", required=True, help="model to start from (Hugging Face id or folder); the encoder stays frozen")
    ap.add_argument("--emb", required=True, help="(N, D) latents of every frame of the training data (pfi.embed)")
    ap.add_argument("--data", required=True, help="training data .h5 (action, ep_len, ep_offset)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--wd", type=float, default=1e-3)
    ap.add_argument("--warmup_frac", type=float, default=0.01)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--emb2", default=None, help="second data set (pfi.onpolicy segments): latents")
    ap.add_argument("--data2", default=None, help="second data set: .h5 with action, ep_len, ep_offset")
    ap.add_argument("--mix2", type=float, default=0.25, help="fraction of every batch drawn from the second data set")
    ap.add_argument("--stride2", type=int, default=5, help="second data set: clips start every stride2 rows (its latents "
                                                           "lie at the action-block boundaries)")
    ap.add_argument("--emb_half", type=int, default=0, help="1: keep the latents on the GPU in fp16")
    ap.add_argument("--history", type=int, default=3, help="frames of history of the predictor")
    ap.add_argument("--frameskip", type=int, default=5, help="environment steps per action block")
    ap.add_argument("--val_frac", type=float, default=0.02)
    ap.add_argument("--bn_batches", type=int, default=200)
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--precision", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=3072)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dev = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # ---------------- model: only the predictor side is trained
    cfg = resolve_config(args.init)
    model = load_model(args.init, device=args.device)            # eval mode, no gradients anywhere
    train_mods = torch.nn.ModuleList([model.predictor, model.action_encoder, model.pred_proj])
    train_mods.requires_grad_(True)
    params = [p for p in train_mods.parameters()]

    # ---------------- data: latents and z-scored actions on the GPU
    import h5py
    with h5py.File(args.data, "r") as f:
        meta = {k: f[k][:] for k in ("action", "ep_len", "ep_offset")}
    meta["action"] = meta["action"].reshape(len(meta["action"]), -1)
    assert int(meta["ep_len"].sum()) == len(meta["action"]), "ep_len does not cover the rows"
    assert (np.diff(meta["ep_offset"]) == meta["ep_len"][:-1]).all(), "trajectories are not contiguous rows"
    act = meta["action"].astype(np.float32)
    ok = ~np.isnan(act).any(1)
    a_mean, a_std = act[ok].mean(0), act[ok].std(0)
    act = np.nan_to_num((act - a_mean) / a_std, nan=0.0).astype(np.float32)
    Z = np.load(args.emb, mmap_mode="r")
    assert Z.shape[0] == act.shape[0], (Z.shape, act.shape)
    N1 = Z.shape[0]
    meta2 = None
    if args.emb2:  # second data set; its actions are z-scored with the statistics of the training data
        with h5py.File(args.data2, "r") as f:
            meta2 = {k: f[k][:] for k in ("action", "ep_len", "ep_offset")}
        a2 = meta2["action"].reshape(len(meta2["action"]), -1).astype(np.float32)
        a2 = np.nan_to_num((a2 - a_mean) / a_std, nan=0.0).astype(np.float32)
        Z2 = np.load(args.emb2, mmap_mode="r")
        assert Z2.shape[0] == a2.shape[0] and Z2.shape[1] == Z.shape[1], (Z2.shape, a2.shape)
        Z = np.concatenate([np.asarray(Z), np.asarray(Z2, dtype=Z.dtype)])
        act = np.concatenate([act, a2])
    if args.emb_half:  # copy in chunks: a full fp32 copy of a large set would not fit next to the fp16 one
        Zg = torch.empty(Z.shape, dtype=torch.float16, device=dev)
        for i in range(0, len(Z), 1 << 20):
            Zg[i:i + (1 << 20)] = torch.from_numpy(np.ascontiguousarray(Z[i:i + (1 << 20)])).to(dev).half()
    else:
        Zg = torch.from_numpy(np.ascontiguousarray(Z)).to(dev)
    Ag = torch.from_numpy(act).to(dev)
    A = act.shape[1]
    H, fs = args.history, args.frameskip
    T = H + 1                                 # frames per clip: H frames of history, each with the next frame as target
    span = T * fs
    ep_len, ep_off = meta["ep_len"].astype(np.int64), meta["ep_offset"].astype(np.int64)
    starts = np.concatenate([off + np.arange(L - span + 1) for L, off in zip(ep_len, ep_off) if L >= span])
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(starts), generator=g)
    n_val = int(args.val_frac * len(starts))
    val_starts = torch.from_numpy(starts[perm[:n_val].numpy()]).to(dev)
    tr_starts = torch.from_numpy(starts[perm[n_val:].numpy()]).to(dev)
    tr_starts2 = val_starts2 = None
    b2 = 0
    if meta2 is not None:
        l2, o2 = meta2["ep_len"].astype(np.int64), meta2["ep_offset"].astype(np.int64) + N1
        st2 = np.concatenate([off + np.arange(0, L - span + 1, args.stride2) for L, off in zip(l2, o2) if L >= span])
        p2 = torch.randperm(len(st2), generator=g)
        n_val2 = min(int(args.val_frac * len(st2)), 20000)
        val_starts2 = torch.from_numpy(st2[p2[:n_val2].numpy()]).to(dev)
        tr_starts2 = torch.from_numpy(st2[p2[n_val2:].numpy()]).to(dev)
        b2 = int(round(args.mix2 * args.batch))
        print(f"second data set: {len(st2)} clips, {b2} of {args.batch} per batch", flush=True)
    frame_off = torch.arange(T, device=dev) * fs
    act_off = torch.arange(span, device=dev)

    def batch_at(s):  # s: (B,) clip starts -> latents (B, T, D), actions (B, T, fs * A)
        emb = Zg[s[:, None] + frame_off[None]].float()
        a = Ag[s[:, None] + act_off[None]].view(len(s), T, fs * A)
        return emb, a

    amp_dtype = torch.float16 if (args.precision == "fp16" and dev.type == "cuda") else None
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype is not None)

    def errors(emb, a):
        """(B, H, D) errors of the predicted next latents at the H teacher-forced positions."""
        with torch.autocast("cuda", dtype=amp_dtype, enabled=amp_dtype is not None):
            pred = model.predict(emb[:, :H], model.action_encoder(a)[:, :H])
        return pred.float() - emb[:, 1:H + 1]

    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd)
    steps_per_epoch = len(tr_starts) // args.batch
    total = int(round(args.epochs * steps_per_epoch))
    warm = max(1, int(args.warmup_frac * total))

    def lr_at(step):
        if step < warm:
            return args.lr * step / warm
        return args.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total - warm)))

    def bn_forward(_m, s):
        errors(*batch_at(s))

    def mix(s1):  # replace b2 clips of the batch by random clips of the second data set
        if not b2:
            return s1
        return torch.cat([s1[:args.batch - b2], tr_starts2[torch.randint(len(tr_starts2), (b2,), device=dev)]])

    def rand_batches(n):
        for _ in range(n):
            yield mix(tr_starts[torch.randint(len(tr_starts), (args.batch,), device=dev)])

    @torch.no_grad()
    def validate():
        train_mods.eval()
        res = {}
        for name, vs in (("val_mse", val_starts), ("val2_mse", val_starts2)):
            if vs is None:
                continue
            acc, n = 0.0, 0
            for i in range(0, len(vs), 1024):
                s = vs[i:i + 1024]
                acc += float(errors(*batch_at(s)).pow(2).mean()) * len(s)
                n += len(s)
            res[name] = acc / max(n, 1)
        return res

    meta_out = {"args": vars(args), "n_clips": int(len(starts)), "n_train": int(len(tr_starts)),
                "n_train2": int(len(tr_starts2)) if tr_starts2 is not None else 0,
                "steps_per_epoch": steps_per_epoch, "total_steps": total,
                "n_params_trained": int(sum(p.numel() for p in params))}
    json.dump(meta_out, open(out / "meta.json", "w"), indent=1)
    json.dump(cfg, open(out / "config.json", "w"), indent=1)
    print(json.dumps(meta_out), flush=True)
    logf = open(out / "log.jsonl", "a")

    precise_bn(train_mods, rand_batches(args.bn_batches), bn_forward, args.bn_batches)
    rec = {"step": 0, **validate()}
    logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)

    step, t0 = 0, time.time()
    for ep in range(math.ceil(args.epochs)):
        order = tr_starts[torch.randperm(len(tr_starts), device=dev)]
        train_mods.train()
        for i in range(steps_per_epoch):
            if step >= total:
                break
            s = mix(order[i * args.batch:(i + 1) * args.batch])
            lr = lr_at(step)
            for gp in opt.param_groups:
                gp["lr"] = lr
            loss = errors(*batch_at(s)).pow(2).mean()
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            gn = torch.nn.utils.clip_grad_norm_(params, args.grad_clip)
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % args.log_every == 0:
                rec = {"step": step, "epoch": ep, "lr": lr, "loss": float(loss), "gnorm": float(gn),
                       "steps_s": step / (time.time() - t0)}
                logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
        precise_bn(train_mods, rand_batches(args.bn_batches), bn_forward, args.bn_batches)
        rec = {"epoch": ep, "step": step, **validate(), "elapsed_s": time.time() - t_start}
        logf.write(json.dumps(rec) + "\n"); logf.flush(); print(rec, flush=True)
        model.requires_grad_(False)
        torch.save(model.state_dict(), out / "weights.tmp")
        os.replace(out / "weights.tmp", out / "weights.pt")
        train_mods.requires_grad_(True)
    (out / "DONE").write_text(f"{time.time() - t_start:.1f}\n")


if __name__ == "__main__":
    main()
