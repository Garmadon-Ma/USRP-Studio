"""Evaluate T6 modulation and eight BPSK emitters on held-out Recovered recordings."""
from pathlib import Path
import sys
import argparse
import json
import hashlib
import numpy as np
from threadpoolctl import threadpool_limits
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from usrp_studio.recognition import LABELS, checkpoint, iq_input, scores, load_model


def verify(root, folder):
    manifest = (root / "manifest.json").read_bytes()
    rows = json.loads(manifest)["records"]
    for task, labels in LABELS.items():
        weights = folder / (task + ".npz")
        if not weights.exists():
            weights = checkpoint(folder, task)
        report = json.loads(weights.with_suffix(".json").read_bytes())
        lf = manifest.replace(b"\r\n", b"\n")
        digests = {hashlib.sha256(text).hexdigest() for text in (lf, lf.replace(b"\n", b"\r\n"))}
        if report["manifest_sha256"] not in digests:
            raise ValueError("Dataset manifest mismatch")
        if hashlib.sha256(weights.read_bytes()).hexdigest() != report['model_sha256']:
            raise ValueError("Model hash mismatch")
        cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
        for row in rows:
            if row["split"] != "test" or (row["tx"] != "T6" if task == "modulation" else row["mod"] != "BPSK"):
                continue
            arr = np.load(root / row["file"], mmap_mode="r")
            idx = labels.index(row["tx" if task == "emitter" else "mod"])
            for i in range(0, len(arr), 32):
                x = iq_input(arr[i:i+32], task)
                pred = scores(x, load_model(weights, task)).argmax(1)
                cm[idx] += np.bincount(pred, minlength=len(labels))
        print(task, cm.sum(), cm.trace(), cm.trace()/cm.sum(), cm, flush=True)
        assert int(cm.sum()) == report["test"]
        # GPU and desktop CPU kernels may differ near decision boundaries.
        print("Confusion matrix delta vs GPU", cm - np.asarray(report.get("fp32_confusion",report["confusion"])), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    with threadpool_limits(limits=1, user_api="blas"):
        verify(args.root, args.folder)
