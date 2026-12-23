"""Audit split membership and compare exact IQ segments without trusting filenames alone."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def audit(root):
    raw = (root / "manifest.json").read_bytes()
    doc = json.loads(raw)
    if (doc["length"], doc["rate"], doc["kind"]) != (1024, 400000, "recovered"):
        raise ValueError("Unexpected input format")
    summary = {"manifest_sha256": hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
               "sets": {}, "overlap": {}}
    files = set()
    hashes = {}
    for split in ("train", "val", "test"):
        items = set()
        records = samples = 0
        for row in doc["records"]:
            if not row["source"].endswith("__recovered_real_I.csv") or (
                    row["tx"], row["mod"], row["repeat"]) == ("T4", "16QAM", 5):
                raise ValueError(row["source"])
            number = int(row["source"].split("/")[2])
            if not 1 <= number <= 10 or number != row["repeat"]:
                raise ValueError(row["source"])
            expected = "train" if number <= 6 else "val" if number <= 8 else "test"
            if row["split"] != expected:
                raise ValueError(row["file"])
            if expected != split:
                continue
            path = root / row["file"]
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            if digest != row["sha256"] or digest in files:
                raise ValueError(f"Modified or duplicated recording {path}")
            files.add(digest)
            z = np.load(path, mmap_mode="r", allow_pickle=False)
            if z.dtype != np.complex64 or z.shape != (row["count"], 1024):
                raise ValueError(f"Invalid recording {path}")
            items.update(hashlib.sha256(x).digest() for x in z)
            records += 1
            samples += len(z)
        summary["sets"][split] = dict(recordings=records, samples=samples, unique=len(items))
        for key, previous in hashes.items():
            summary["overlap"][key + "_" + split] = len(items & previous)
        hashes[split] = items
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    summary = audit(parser.parse_args().root)
    print(json.dumps(summary, indent=2))
    if any(summary["overlap"].values()):
        raise SystemExit("Identical IQ segments across sets")
