"""Verify the batch receiver against the Python receiver and create dense segment lists."""
import argparse
import base64
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np
from window_scan import reference


def validate(job):
    root, dest, row = job
    mod, n = row['mod'], row['count']
    path = root / row['file']
    z = np.load(path, mmap_mode="r", allow_pickle=False)
    with np.load(dest / (row['sha256'] + ".npz"), allow_pickle=False) as batch:
        mask = batch['mask']
        info = batch['info']
    assert mask.shape == (n-15,) and info.shape == (n-15, 4) and np.all(mask <= 1)
    bound = {"BPSK":.25,"QPSK":.25,"8PSK":.65*np.sin(np.pi/8),
             "16PSK":.65*np.sin(np.pi/16),"16QAM":.18,"64QAM":.18}[mod]
    diff = np.abs(info[:,0] - bound)
    # Check edges, midpoint, accepted/rejected cases, random windows, and boundary cases.
    rng = np.random.default_rng(int(row['sha256'][:16],16))
    check = {0, n-16, (n-1)//2-8, int(diff.argmin()), *np.where(diff < 1e-6)[0]}
    for group in (0,1):
        idx = np.flatnonzero(mask==group)
        if idx.size:
            check.update(rng.choice(idx, min(3,idx.size), replace=False))
    errors, mismatch = [], 0
    for i in sorted(check):
        accepted, result = reference(z, i, mod)
        if accepted != mask[i]:
            mismatch += 1
        errors.append(np.abs(info[i,:3]-result))
    if mismatch:
        raise ValueError((row["file"], mismatch))
    # Exactly the same clamped window as read_window. Do not stitch surviving blocks.
    valid = mask[np.clip(np.arange(n)-8, 0, n-16)]
    packed = base64.b64encode(np.packbits(valid)).decode("ascii")
    return (row, dict(count=n, kept=int(valid.sum()), mask=packed),
            len(check), np.nanmax(errors, axis=0))


def main(args):
    raw = (args.root / "manifest.json").read_bytes()
    rows = json.loads(raw)["records"]
    report = dict(schema=1, manifest_sha256=hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest(),
                  length=1024, window=16, sps=16, span=4, alpha=.5, recordings={})
    summary = {}
    validated = 0
    delta = np.zeros(3)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for row, record, count, error in pool.map(validate, [(args.root,args.scan,r) for r in rows]):
            report["recordings"][row["sha256"]] = record
            validated += count
            delta = np.maximum(delta, error)
            for key in ("all", row["mod"], row["split"]):
                totals = summary.setdefault(key, Counter())
                totals.update(dict(original=record["count"], kept=record["kept"],
                                   removed=record["count"]-record["kept"]))
    assert len(report["recordings"]) == len(rows)
    report.update(summary=summary, compared=validated, max_delta=delta.tolist())
    print(summary, "compared", validated, "max delta",delta,flush=True)
    tmp = args.output.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2), encoding="utf-8")
    tmp.replace(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("scan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    main(parser.parse_args())

