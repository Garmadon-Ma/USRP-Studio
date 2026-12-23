"""Train on all valid segments. Use validation accuracy for checkpoint selection only."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.mlp_baseline import LABELS, scores


def load_split(rows, task, split, folder, device):
    xx, yy = [], []
    for row in rows:
        if row["split"] != split or (task == "emitter" and row["mod"] != "BPSK"):
            continue
        x = np.load(folder / task / row["file"], allow_pickle=False)
        if len(x) != row["count"] or not np.isfinite(x).all():
            raise ValueError(row["file"])
        xx.append(x)
        label = row["tx" if task == "emitter" else "mod"]
        yy.append(np.full(len(x), LABELS[task].index(label), np.int64))
    return tuple(torch.from_numpy(np.concatenate(a)).to(device) for a in (xx, yy))


def train(args, task):
    device = torch.device(args.device)
    torch.manual_seed(1024)
    labels = LABELS[task]
    raw = (args.root / "manifest.json").read_bytes()
    rows = json.loads(raw)["records"]
    x, y = load_split(rows, task, "train", args.features, device)
    val, truth = load_split(rows, task, "val", args.features, device)
    scale, mean = torch.std_mean(x, 0)
    scale = scale.clamp_min(1e-6)

    def norm(a):
        return ((a - mean) / scale).clamp(-8, 8)

    x, val = norm(x), norm(val)
    net = nn.Sequential(nn.Linear(x.size(1), 96), nn.ReLU(), nn.Linear(96, 64),
                        nn.ReLU(), nn.Linear(64, len(labels))).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=.004)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs, eta_min=.00025)
    loss = nn.CrossEntropyLoss(weight=len(y)/len(labels)/torch.bincount(y).float())
    best, history = -1, []
    for epoch in range(1, args.epochs+1):
        net.train()
        for idx in torch.randperm(len(y), device=device).split(8192):
            opt.zero_grad(set_to_none=True)
            loss(net(x[idx]), y[idx]).backward()
            opt.step()
        schedule.step()
        net.eval()
        with torch.no_grad():
            pred = torch.cat([net(a).argmax(1) for a in val.split(32768)])
            acc = (pred == truth).float().mean().item()
        history.append(acc)
        print(task, epoch, f"val {acc:.6f}", flush=True)
        if acc > best:
            best, best_epoch, state = acc, epoch, copy.deepcopy(net.state_dict())
    net.load_state_dict(state)
    model = dict(labels=np.array(labels), mean=mean.cpu().numpy(), scale=scale.cpu().numpy())
    for j, layer in enumerate(net[::2]):
        model[f"w{j}"] = layer.weight.detach().cpu().numpy().T.copy()
        model[f"b{j}"] = layer.bias.detach().cpu().numpy()
    test, actual = load_split(rows, task, "test", args.features, "cpu")
    # Evaluate the exported NumPy path, including float32 arithmetic.
    guess = np.concatenate([scores(a.numpy(), model).argmax(1) for a in test.split(16384)])
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    np.add.at(cm, (actual.numpy(), guess), 1)
    report = dict(task=task, device=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu",
                  seed=1024, labels=labels, manifest_sha256=hashlib.sha256(raw).hexdigest(),
                  train=len(y), val=len(truth), test=len(actual), validation=history,
                  best_epoch=best_epoch, accuracy=float(cm.trace()/cm.sum()), confusion=cm.tolist())
    print(task, report["accuracy"], cm, flush=True)
    args.out.mkdir(exist_ok=True, parents=True)
    np.savez(args.out / (task + ".npz"), **model)
    (args.out / (task + ".json")).write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("features", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=24)
    p.add_argument("--task", choices=LABELS)
    args = p.parse_args()
    torch.set_num_threads(4)
    for task in ([args.task] if args.task else ["emitter", "modulation"]):
        train(args, task)
