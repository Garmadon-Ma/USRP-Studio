"""Compute independent raw-IQ features for each recording, in small batches."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.mlp_baseline import features


def extract(job):
    root, out, row = job
    data = np.load(root / row["file"], mmap_mode="r", allow_pickle=False)
    if data.shape != (row["count"], 1024):
        raise ValueError(row["file"])
    for task in (["emitter", "modulation"] if row["mod"] == "BPSK" else ["modulation"]):
        target = out / task / row["file"]
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            continue
        x = np.concatenate([features(data[j:j+256], task) for j in range(0, len(data), 256)])
        if not np.isfinite(x).all():
            raise ValueError(row["file"])
        temp = target.with_suffix(".partial")
        with temp.open("wb") as f:
            np.save(f, x, allow_pickle=False)
        temp.replace(target)
    return row["file"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    manifest = json.loads((args.root / "manifest.json").read_text())
    with ProcessPoolExecutor(args.workers) as pool:
        for j, name in enumerate(pool.map(extract, ((args.root, args.out, r) for r in manifest["records"])), 1):
            if j % 20 == 0 or j == len(manifest["records"]):
                print(j, name, flush=True)
