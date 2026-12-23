from __future__ import annotations

from datetime import datetime, timezone
from hashlib import sha256
import json
import os
from pathlib import Path
import uuid

import numpy as np


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name+".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def file_hash(path):
    result = sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4*1024*1024), b""):
            result.update(block)
    return result.hexdigest()


class AttemptStore:
    def __init__(self, root, task, context):
        self.task, self.context = task, context
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        self.attempt_id = f"{stamp}-{uuid.uuid4().hex[:12]}"
        self.folder = Path(root) / f"distance_{task['distance']:g}m" / task["modulation"] / f"iq_{task['rate']}" / task["task_id"] / self.attempt_id
        self.folder.mkdir(parents=True, exist_ok=False)
        self.arrays, self.counts = {}, {}
        atomic_json(self.folder/"request.json", {"task": task, "context": context,
                    "attempt_id": self.attempt_id, "started_utc": utc_now()})

    def allocate(self, name, count):
        self.arrays[name] = np.lib.format.open_memmap(self.folder/(name+".npy"), mode="w+",
                                                    dtype=np.dtype("<c8"), shape=(count,))
        self.counts[name] = 0

    def append(self, name, samples):
        offset = self.counts[name]
        if offset+len(samples) > len(self.arrays[name]):
            raise ValueError("保存点数超过分配长度")
        self.arrays[name][offset:offset+len(samples)] = samples
        self.counts[name] += len(samples)

    def close_arrays(self):
        for array in self.arrays.values():
            array.flush()
            array._mmap.close()
        self.arrays.clear()

    def finish(self, metadata):
        for name, array in self.arrays.items():
            if self.counts[name] != len(array):
                raise ValueError(f"{name}点数不完整")
        self.close_arrays()
        files = []
        for name, count in self.counts.items():
            path = self.folder/(name+".npy")
            stored = np.load(path, mmap_mode="r", allow_pickle=False)
            if stored.shape != (count,) or stored.dtype != np.dtype("<c8"):
                raise ValueError("保存数据的形状或类型校验失败")
            stored._mmap.close()
            files.append({"name": path.name, "samples": count, "dtype": "complex64",
                          "bytes": path.stat().st_size, "sha256": file_hash(path)})
        receipt = {"status": "success", "task": self.task, "context": self.context,
                   "attempt_id": self.attempt_id, "finished_utc": utc_now(),
                   "metadata": metadata, "files": files}
        atomic_json(self.folder/"receipt.json", receipt)
        return receipt

    def fail(self, error):
        self.close_arrays()
        atomic_json(self.folder/"receipt.json", {"status": "failed", "task": self.task,
            "context": self.context, "attempt_id": self.attempt_id, "finished_utc": utc_now(),
            "written_samples": self.counts, "error": str(error),
            "note": "Preallocated NPY files from this attempt are incomplete and must not be used as valid captures."})


def find_completed(root, task, context):
    parent = Path(root) / f"distance_{task['distance']:g}m" / task["modulation"] / f"iq_{task['rate']}" / task["task_id"]
    for path in sorted(parent.glob("*/receipt.json"), reverse=True):
        try:
            receipt = json.loads(path.read_text(encoding="utf-8"))
            if (receipt["status"] != "success" or receipt["task"] != task
                    or receipt["context"] != context or not receipt.get("files")):
                continue
            base_name = 'original_iq.npy' if task['rate']==task['hardware_rate'] else (f"baseband_{task['rate']//1000}k.npy" if task['rate']%1000==0 else f"baseband_{task['rate']}.npy")
            expected = {base_name:round(task['duration']*task['rate'])}
            if task['rate']!=task['hardware_rate'] and context.get('save_hardware'):
                raw_name=f"hardware_{task['hardware_rate']//1000}k_with_prefix.npy" if task['hardware_rate']%1000==0 else f"hardware_{task['hardware_rate']}_with_prefix.npy"
                expected[raw_name]=round(task['duration']*task['hardware_rate'])+240
            if ({f['name']:f['samples'] for f in receipt['files']}!=expected
                    or receipt['metadata']['baseband_filename']!=base_name
                    or receipt['metadata']['baseband_samples']!=expected[base_name]
                    or receipt['metadata']['simulated']!=(context['backend']=='simulation')):
                continue
            valid = True
            for info in receipt["files"]:
                name = info["name"]
                if Path(name).name != name:
                    valid = False
                    break
                data = path.parent/name
                if not data.is_file() or data.stat().st_size != info["bytes"] or file_hash(data) != info["sha256"]:
                    valid = False
                    break
            if valid:
                return path, receipt
        except (OSError, ValueError, KeyError, TypeError):
            continue
    return None
