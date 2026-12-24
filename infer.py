"""Run BambooSR on the published simulation test split or Run 2 wall sample."""
import argparse
from pathlib import Path

import numpy as np
import torch

from model import load_model


def read_events(sample, path, limit):
    if sample == "wall":
        with np.load(path, allow_pickle=False) as f:
            return f["event_index"][:limit], f["lr_pe"][:limit], None

    import h5py

    with h5py.File(path, "r") as f:
        idx = f["splits/test"][:limit]
        # Read in file order for h5py, then restore the published split order.
        rows, inverse = np.unique(idx, return_inverse=True)
        return idx, f["lr"][rows][inverse], f["hr"][rows][inverse]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", choices=["wall", "sim"])
    parser.add_argument("data", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--limit", type=int, help="Use only the first N events")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")
    output = args.output or Path(f"{args.sample}_predictions.npz")
    if output.suffix != ".npz" or output.resolve() == args.data.resolve():
        parser.error("Choose a separate .npz output file")

    ids, lr, target = read_events(args.sample, args.data, args.limit)
    model = load_model(device=args.device)
    hr = np.empty((len(ids), 1261), dtype=np.float32)
    for start in range(0, len(ids), args.batch_size):
        batch = slice(start, start + args.batch_size)
        hr[batch] = model(lr[batch]).cpu().numpy()

    np.savez_compressed(output, event_index=ids, hr=hr)
    print(f"Saved {len(ids)} events to {output}")
    if target is not None:
        error = hr.astype(np.float64) - target
        print(f"RMSE: {np.sqrt(np.mean(error**2)):.4f} PE/channel")


if __name__ == "__main__":
    main()
