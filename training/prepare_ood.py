"""Create four balanced, non-overlapping OOD sets of 100 complex 1024-point inputs."""
from pathlib import Path
import argparse
import hashlib
import json
import pickle
import zipfile
import numpy as np


class NumpyReader(pickle.Unpickler):
    def find_class(self, module, name):
        allowed = {("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
                   ("numpy", "ndarray"): np.ndarray, ("numpy", "dtype"): np.dtype}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError("Unexpected object in SingleDay")
        return allowed[module, name]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def sample(x, count, rng):
    if x.ndim != 2 or x.shape[1] not in (128, 256) or not np.iscomplexobj(x):
        raise ValueError("Expected IQ frames of 128 or 256 complex samples")
    step = 1024 // x.shape[1]
    n = len(x) // step
    for index in sorted(rng.choice(n, count, replace=False)):
        start = int(index) * step
        block = x[start:start+step].reshape(-1).astype(np.complex64)
        if not np.isfinite(block).all() or not np.any(block):
            raise ValueError("Invalid OOD samples")
        yield start, step, block


def save(root, rows, label, frames, count, rng, **fields):
    target = root / label
    target.mkdir(exist_ok=True)
    number = sum(r["label"] == label for r in rows)
    for start, step, block in sample(frames, count, rng):
        number += 1
        path = target / f"{number}.npy"
        if not path.exists():
            with path.open("xb") as f:
                np.save(f, block, allow_pickle=False)
        if not np.array_equal(np.load(path, allow_pickle=False), block):
            raise ValueError(f"Existing file differs: {path}")
        rows.append(dict(label=label, number=number, start=start, frames=step,
                         frame_length=frames.shape[1], sha256=digest(path), **fields))


def manifest(folder, rows, sources):
    assert len(rows) == 200 and len({r["sha256"] for r in rows}) == 200
    doc = dict(length=1024, seed=1024, offset_basis="zero-based within SNR or TX/RX",
               sources=sources, records=rows)
    path = folder/"manifest.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print(folder, len(rows), digest(path), flush=True)


def prepare(root, archive):
    base = root/"识别切片"
    mod = base/"调制方式OOD"
    emit = base/"辐射源OOD"
    emit.mkdir(exist_ok=True)
    rows, sources = [], {}
    for name in ("CPFSK", "WBFM"):
        path = mod/"原始文件"/(name+".csv")
        sources[path.name] = digest(path)
        data = np.loadtxt(path, delimiter=",", dtype=np.float32)
        assert data.shape == (40000,129) and np.isfinite(data).all()
        rng = np.random.default_rng(1024)
        snr = float(data[:,-1].max())
        group = data[data[:,-1] == snr,:-1]
        assert snr == 18 and group.shape == (2000,128)
        iq = group[::2] + 1j*group[1::2]
        save(mod, rows, name, iq, 100, rng, snr_db=snr)
    manifest(mod, rows, sources)
    if archive is None:
        return
    with zipfile.ZipFile(archive) as z, z.open("SingleDay.pkl") as f:
        day = NumpyReader(f).load()
    rows = []
    eq = day["equalized_list"].index(1)
    assert len(day["rx_list"]) == 10
    for tx in ("1-11","10-11"):
        rng = np.random.default_rng(1024)
        tx_index = day["tx_list"].index(tx)
        for i, rx in enumerate(day["rx_list"]):
            a = day["data"][tx_index][i][0][eq]
            assert a.shape == (800,256,2)
            save(emit, rows, tx, a[:,:,0]+1j*a[:,:,1], 10, rng,
                 rx=rx, tx=tx, date=day["capture_date_list"][0], equalized=1)
    manifest(emit, rows, {archive.name:digest(archive)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("archive", type=Path)
    args = parser.parse_args()
    prepare(args.root, args.archive)
