"""Check the archived MLP baseline against the held-out recordings, without the feature cache."""
from pathlib import Path
import sys
import argparse
import json
import hashlib
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.mlp_baseline import LABELS, features, scores, load_model


def verify(root, folder):
    manifest = (root / "manifest.json").read_bytes()
    rows = json.loads(manifest)["records"]
    for task, labels in LABELS.items():
        report = json.loads((folder / (task + ".json")).read_text())
        lf = manifest.replace(b"\r\n", b"\n")
        digests = {hashlib.sha256(text).hexdigest() for text in (lf, lf.replace(b"\n", b"\r\n"))}
        if report["manifest_sha256"] not in digests:
            raise ValueError("Dataset manifest mismatch")
        cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
        for row in rows:
            if row["split"] != "test" or (task == "emitter" and row["mod"] != "BPSK"):
                continue
            arr = np.load(root / row["file"], mmap_mode="r")
            idx = labels.index(row["tx" if task == "emitter" else "mod"])
            for i in range(0, len(arr), 256):
                x = features(arr[i:i+256], task)
                pred = scores(x, load_model(folder, task)).argmax(1)
                cm[idx] += np.bincount(pred, minlength=len(labels))
        print(task, cm.sum(), cm.trace(), cm.trace()/cm.sum(), cm, flush=True)
        np.testing.assert_array_equal(cm, report["confusion"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    verify(args.root, args.folder)
