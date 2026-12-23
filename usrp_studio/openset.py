"""Open-set scoring using a fixed, checkpoint-specific ID validation population."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import numpy as np

from .recognition import LENGTH

OOD_FOLDERS = {"modulation": "调制方式OOD", "emitter": "辐射源OOD"}



def ood_folder(root, task):
    return Path(root) / "识别切片" / OOD_FOLDERS[task]


def ood_groups(root, task):
    folder = ood_folder(root, task)
    index = folder / "manifest.json"
    if not index.is_file():
        return {}
    doc = json.loads(index.read_bytes())
    if doc["length"] != LENGTH:
        raise ValueError("未知类片段长度不匹配")
    groups = {}
    for entry in doc["records"]:
        label = entry["label"]
        if not label or label in (".","..") or Path(label).name != label:
            raise ValueError("无效的 未知类目录")
        items = groups.setdefault(label, [])
        if entry["number"] != len(items)+1 or entry["frames"] * entry["frame_length"] != LENGTH:
            raise ValueError("未知类片段编号或长度错误")
        items.append(entry)
    return groups


def read_ood(folder, label, entry):
    path = (folder / label / f"{entry['number']}.npy").resolve()
    if not path.is_relative_to(folder.resolve()) or hashlib.sha256(path.read_bytes()).hexdigest()!=entry["sha256"]:
        raise ValueError("未知类文件与切片清单不一致")
    data = np.load(path, allow_pickle=False)
    if data.shape != (LENGTH,) or not np.iscomplexobj(data) or not np.isfinite(data).all():
        raise ValueError("无效的 未知类切片")
    return path, data


@lru_cache(maxsize=8)
def _fingerprint(path, modified, size):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reference(model, task, assets):
    path = Path(model).resolve()
    stat = path.stat()
    sha = _fingerprint(path, stat.st_mtime_ns, stat.st_size)
    data = Path(assets) / (sha+".npz")
    if not data.is_file():
        raise ValueError("此权重缺少已知类验证分布，请选择已校准的模型")
    return _distribution(data, task, sha, data.stat().st_mtime_ns)


@lru_cache(maxsize=4)
def _distribution(path, task, sha, modified):
    with np.load(path, allow_pickle=False) as doc:
        if str(doc['task']) != task or str(doc['sha256']) != sha:
            raise ValueError("已知类分布与模型不匹配")
        values = doc["MSP"]
    if (values.ndim != 1 or not values.size or not np.isfinite(values).all()
            or values.min() < 0 or values.max() > 1):
        raise ValueError("已知类分布数据无效")
    return values
