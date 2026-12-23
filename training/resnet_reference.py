"""Write deterministic validation vectors for checking the NumPy desktop runtime."""
from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
import torch
from train_resnet18 import ResNet18, LABELS


def reference(root, folder, task, output):
    weights = folder / (task + ".npz")
    report = json.loads((folder / (task + ".json")).read_text())
    assert report["model_sha256"] == hashlib.sha256(weights.read_bytes()).hexdigest()
    assert tuple(report["labels"]) == LABELS[task]
    torch.set_num_threads(4)
    net = ResNet18(len(LABELS[task])).eval()
    with np.load(weights, allow_pickle=False) as archive:
        net.load_state_dict({k: torch.from_numpy(archive[k]) for k in net.state_dict() if k in archive})
    rows = json.loads((root / "manifest.json").read_bytes())["records"]
    inputs = []
    for row in rows:
        if row["split"] != "val" or (row["tx"] != "T6" if task == "modulation" else row["mod"] != "BPSK"):
            continue
        z = np.load(root / row["file"], mmap_mode="r", allow_pickle=False)
        inputs.append(z[[0, len(z)//2, -1]])
    raw = np.concatenate(inputs)
    x = torch.view_as_real(torch.from_numpy(raw))
    if task == "modulation":
        x = x * torch.rsqrt(x.square().sum((1, 2), keepdim=True).div(1024).clamp_min(1e-20))
    with torch.inference_mode():
        ref = torch.cat([net(batch.transpose(1, 2).unsqueeze(2)) for batch in x.split(32)])
    output.mkdir(exist_ok=True, parents=True)
    np.savez(output / (task + "_reference.npz"), raw=raw, logits=ref.numpy())
    print(task, len(raw), "validation examples", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("models", type=Path)
    p.add_argument("task", choices=LABELS)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    reference(args.root, args.models, args.task, args.output)
