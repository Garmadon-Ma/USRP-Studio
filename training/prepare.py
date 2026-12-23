"""Convert the October R2 captures without mixing repeats or touching source files."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re

import numpy as np
import pyarrow as pa
import pyarrow.csv as csv

SIZE = 1024
MODS = ("BPSK", "QPSK", "8PSK", "16PSK", "16QAM", "64QAM")


def inventory(root):
    rows = []
    for i in sorted(root.glob("data_r2_t*/*/*/*__original_real.csv")):
        txdir, group, rep, filename = i.relative_to(root).parts
        tx = txdir.rsplit("_", 1)[1].upper()
        mod = group.split("_")[2]
        if (not re.fullmatch("T(?:[3-9]|10)", tx) or group != f"1m_400k_{mod}_r2_{tx.lower()}"
                or mod not in MODS or not 1 <= int(rep) <= 10):
            raise ValueError(i)
        stamp = filename.split("__")[0]
        split = "train" if int(rep) <= 6 else "val" if int(rep) <= 8 else "test"
        q = i.with_name(stamp + "__original_imag.csv")
        rows.append(dict(tx=tx, mod=mod, repeat=int(rep), stamp=stamp, split=split,
                         source=i.relative_to(root).as_posix(), sizes=[i.stat().st_size, q.stat().st_size],
                         file=f"{split}/{mod}/{tx}/{rep}_{stamp}.npy"))
    if len(set((r["tx"], r["mod"], r["repeat"]) for r in rows)) != 480:
        raise ValueError("Expected all 8 x 6 x 10 groups")
    return sorted(rows, key=lambda r: (r["mod"] != "BPSK", r["split"], r["source"]))


def column(path):
    table = csv.read_csv(str(path), read_options=csv.ReadOptions(column_names=["x"]),
                         parse_options=csv.ParseOptions(ignore_empty_lines=False),
                         convert_options=csv.ConvertOptions(column_types={"x": pa.float32()}))
    a = table[0].to_numpy()
    if not np.isfinite(a).all():
        raise ValueError(f"Missing or non-finite samples in {path}")
    return a


def convert(root, dest, row):
    src = root / row["source"]
    path = dest / row["file"]
    path.parent.mkdir(exist_ok=True, parents=True)
    meta = path.with_suffix(".json")
    if path.exists() and meta.exists():
        old = json.loads(meta.read_text())
        if all(old[k] == v for k, v in row.items()) and digest(path) == old["sha256"]:
            return old
        raise ValueError(f"Existing shard does not match: {path}")
    i = column(src)
    q = column(src.with_name(row["stamp"] + "__original_imag.csv"))
    if len(i) != len(q) or len(i) < SIZE:
        return dict(row, excluded=True, i_length=len(i), q_length=len(q))
    n, tail = divmod(len(i), SIZE)
    z = np.empty(n * SIZE, np.complex64)
    z.real, z.imag = i[:z.size], q[:z.size]
    tmp = path.with_suffix(".partial")
    with tmp.open("wb") as f:
        np.save(f, z.reshape(n, SIZE), allow_pickle=False)
    result = dict(row, count=n, tail=tail, sha256=digest(tmp))
    tmp.replace(path)
    save(meta, result)
    return result


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--workers", type=int, default=3)
    args = p.parse_args()
    pa.set_cpu_count(6)
    rows = inventory(args.root)
    args.dest.mkdir(parents=True, exist_ok=True)
    print(len(rows), "pairs", flush=True)
    # This repeat has no verified LabVIEW recovery. Keep the source files,
    # but omit both timestamps from rebuilt original-data manifests too.
    rows = [r for r in rows if (r["tx"], r["mod"], r["repeat"]) != ("T4", "16QAM", 5)]
    save(args.dest / "inventory.json", rows)
    records = []
    with ThreadPoolExecutor(args.workers) as pool:
        for r in pool.map(lambda row: convert(args.root, args.dest, row), rows):
            records.append(r)
            if len(records) % 10 == 0 or len(records) == len(rows):
                print(len(records), sum(x.get("count", 0) for x in records), r["file"], flush=True)
    save(args.dest / "manifest.json", dict(length=SIZE, rate=400000, kind="original", records=[x for x in records if "count" in x],
                                          excluded=[x for x in records if "count" not in x]))


if __name__ == "__main__":
    main()

