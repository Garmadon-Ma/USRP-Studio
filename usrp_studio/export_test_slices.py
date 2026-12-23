"""Create per-class NPY files from the held-out recordings without editing the library."""
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
import argparse
import hashlib
import json
import numpy as np

from .segments import DEFAULT_ROOT, LENGTH, blocks, browser_records, recognition_folder, recognition_groups


def export_class(folder, root, recordings):
    folder.mkdir(parents=True, exist_ok=True)
    if not folder.resolve().is_relative_to(root.resolve()):
        raise ValueError(f"切片目录超出数据集范围 {folder}")
    # All segments use the same NPY header and complex64 payload format.
    header = BytesIO()
    np.lib.format.write_array_header_1_0(header, np.lib.format.header_data_from_array_1_0(
        np.empty(LENGTH, dtype=np.complex64)))
    prefix = header.getvalue()
    count = 0
    for row in recordings:
        samples = blocks(root / row["file"])[row["start"]:]
        if len(samples) != row["count"]:
            raise ValueError(row["file"])
        for sample in samples:
            count += 1
            path = folder / f"{count}.npy"
            content = prefix + sample.astype(np.complex64, copy=False).tobytes()
            try:
                with path.open("xb") as stream:
                    stream.write(content)
            except FileExistsError:
                if path.read_bytes() != content:
                    raise ValueError(f"已存在不同内容的切片 {path}")
    return folder, count


def export(root=DEFAULT_ROOT, *, destination=None, skip=None):
    root = Path(root)
    records = browser_records(root, skip=skip)
    target = Path(destination) if destination is not None else root / "识别切片"
    if not target.resolve().is_relative_to(root.resolve()) or target.resolve() == root.resolve():
        raise ValueError("请选择切片库中的单独目录")
    if skip is not None and target.exists() and any(target.iterdir()):
        raise ValueError("重新编号时请使用新的输出目录")
    jobs = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for task in ("modulation", "emitter"):
            base = target / recognition_folder(root, task).name
            for label, rows in recognition_groups(records, task).items():
                jobs.append(pool.submit(export_class, base / label, root, rows))
        result = [job.result() for job in jobs]
    if records[0]["start"]:
        config = {"skip_per_recording": records[0]["start"],
                  "manifest_sha256": hashlib.sha256((root/"manifest.json").read_bytes()).hexdigest()}
        (target/"浏览配置.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--skip", type=int, help="Skip this many segments at the start of each recording")
    parser.add_argument("--destination", type=Path)
    args = parser.parse_args()
    for directory, n in export(args.root, destination=args.destination, skip=args.skip):
        print(directory, n)
