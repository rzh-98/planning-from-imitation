"""Encode every frame of a data set with the frozen encoder of a LeWM model.

  python -m pfi.embed --model quentinll/lewm-pusht --h5 $STABLEWM_HOME/datasets/pusht_expert_train.h5 --out Z.npy

The result (N, D) is the fixed training target of pfi.finetune and the input of pfi.prior.  Frames are read in row order
by DataLoader workers, in chunks of --h5_chunk rows.  The encoder runs in eval mode under fp16 autocast.
"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from pfi.models import load_model, preprocess


@torch.no_grad()
def encode_block(model, block_u8: torch.Tensor, size: int, batch: int, device: str, amp: bool) -> torch.Tensor:
    """(n, H, W, 3) uint8 on the CPU -> (n, D) float32 on the CPU."""
    outs = []
    for i in range(0, block_u8.shape[0], batch):
        x = block_u8[i:i + batch].to(device, non_blocking=True).permute(0, 3, 1, 2)
        x = preprocess(x, size=size)
        with torch.autocast("cuda", dtype=torch.float16, enabled=amp):
            e = model.encode({"pixels": x[:, None]})["emb"][:, 0]
        outs.append(e.float().cpu())
    return torch.cat(outs, 0)


class H5Chunks(torch.utils.data.Dataset):
    """Chunk i -> (i, uint8 tensor (n, H, W, 3)) of the 'pixels' rows [i * chunk, (i + 1) * chunk)."""

    def __init__(self, path, n, chunk):
        self.path, self.n, self.chunk, self.f = path, n, chunk, None

    def __len__(self):
        return (self.n + self.chunk - 1) // self.chunk

    def __getitem__(self, i):
        import h5py
        import hdf5plugin  # noqa: F401  (compression filter of the released data sets)
        if self.f is None:
            self.f = h5py.File(self.path, "r")
        a = i * self.chunk
        return i, torch.from_numpy(self.f["pixels"][a:min(self.n, a + self.chunk)])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="Hugging Face id of an official checkpoint, or a model folder")
    ap.add_argument("--h5", required=True, help="data set (reads 'pixels')")
    ap.add_argument("--h5_chunk", type=int, default=2000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True, help="output .npy")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--amp", type=int, default=1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    assert args.out.endswith(".npy")

    import h5py
    import hdf5plugin  # noqa: F401
    model = load_model(args.model, device=args.device)
    size = int(getattr(getattr(model.encoder, "config", None), "image_size", 224))
    amp = bool(args.amp) and args.device.startswith("cuda")
    with h5py.File(args.h5, "r") as f:
        N = f["pixels"].shape[0]
        first = torch.from_numpy(f["pixels"][:2])
    loader = torch.utils.data.DataLoader(H5Chunks(args.h5, N, args.h5_chunk), batch_size=None, shuffle=False,
                                         num_workers=args.workers, prefetch_factor=2 if args.workers else None)
    D = encode_block(model, first, size, 2, args.device, amp).shape[1]
    tmp = args.out[:-4] + f".tmp{os.getpid()}.npy"
    Z = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(N, D))
    t0, done = time.time(), 0
    for k, (i, block) in enumerate(loader):
        c0 = i * args.h5_chunk
        if args.device.startswith("cuda"):
            block = block.pin_memory()
        Z[c0:c0 + block.shape[0]] = encode_block(model, block, size, args.batch, args.device, amp).numpy()
        done += block.shape[0]
        if k % 16 == 0:
            el = time.time() - t0
            print(f"{done}/{N} frames  {el:.0f}s  eta {el / done * (N - done):.0f}s", flush=True)
    assert done == N, (done, N)
    Z.flush()
    del Z
    os.replace(tmp, args.out)
    info = {"model": args.model, "h5": args.h5, "N": int(N), "D": int(D), "amp": amp, "seconds": time.time() - t0}
    json.dump(info, open(args.out + ".json", "w"), indent=1)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
