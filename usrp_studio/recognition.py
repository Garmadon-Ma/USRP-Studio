"""NumPy CPU inference for the exported 1-D Recovered IQ ResNet-18 (no PyTorch runtime)."""
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

LENGTH = 1024
MODS = ("BPSK", "QPSK", "8PSK", "16PSK", "16QAM", "64QAM")
EMITTERS = tuple(f"T{i}" for i in range(3, 11))
LABELS = {"modulation": MODS, "emitter": EMITTERS}


MODEL_TASKS = {"modulation": "调制识别", "emitter": "辐射源识别"}


def checkpoint(root, task, epoch=1):
    return Path(root) / MODEL_TASKS[task] / f"ResNet18_第{epoch:02d}轮.npz"


def _fuse(weights, conv, bn, stride):
    """Fold BatchNorm in evaluation mode into a temporal convolution."""
    kernel = weights[conv + ".weight"][:, :, 0, :]
    scale = weights[bn + ".weight"] / np.sqrt(weights[bn + ".running_var"] + 1e-5)
    bias = weights[bn + ".bias"] - weights[bn + ".running_mean"] * scale
    matrix = (kernel * scale[:, None, None]).transpose(2, 1, 0)
    return np.ascontiguousarray(matrix.reshape(-1, len(bias))), bias, kernel.shape[2], stride


def load_model(folder, task):
    # Training exports can still be evaluated directly from their output directory.
    path = Path(folder)
    if path.is_dir():
        exported = path / (task + ".npz")
        path = exported if exported.is_file() else checkpoint(path, task)
    if path.suffix.lower() != ".npz" or not path.is_file():
        raise ValueError("未找到模型文件 " + path.name)
    report = path.with_suffix(".json")
    return _read_model(path.resolve(), task, path.stat().st_mtime_ns,
                       report.stat().st_mtime_ns if report.is_file() else None)


@lru_cache(maxsize=4)
def _read_model(path, task, modified_ns, report_ns):
    report = path.with_suffix(".json")
    if report.is_file():
        meta = json.loads(report.read_bytes())
        if meta.get("task") != task or meta.get("model_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
            raise ValueError("模型权重与任务清单不一致")
    with np.load(path, allow_pickle=False) as weights:
        if "kind" not in weights or str(weights["kind"]) != "recovered":
            raise ValueError("需要 LabVIEW Recovered 模型")
        if tuple(weights["labels"]) != LABELS[task] or str(weights["architecture"]) != "resnet18_iq":
            raise ValueError("模型结构或类别与当前版本不一致")
        norm = str(weights["normalization"])
        if norm != ("rms" if task == "modulation" else "identity"):
            raise ValueError("模型输入配置不匹配")
        stem = _fuse(weights, "conv1", "bn1", 2)
        blocks = []
        for stage in range(1, 5):
            for index in range(2):
                prefix = f"layer{stage}.{index}."
                stride = 2 if stage > 1 and index == 0 else 1
                skip = (_fuse(weights, prefix+"downsample.0", prefix+"downsample.1", 2)
                        if stride == 2 else None)
                blocks.append((_fuse(weights, prefix+"conv1", prefix+"bn1", stride),
                               _fuse(weights, prefix+"conv2", prefix+"bn2", 1), skip))
        head, bias = weights["fc.weight"].T, weights["fc.bias"]
        if head.shape != (512, len(LABELS[task])) or bias.shape != (len(LABELS[task]),):
            raise ValueError("模型输出类别数不匹配")
        return stem, blocks, head, bias


def _conv(x, layer):
    weights, bias, k, stride = layer
    if k == 1:
        windows = x[:, ::stride, :]
    else:
        pad = k // 2
        padded = np.pad(x, ((0, 0), (pad, pad), (0, 0)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, k, axis=1)
        windows = windows[:, ::stride].transpose(0, 1, 3, 2)
    flat = np.ascontiguousarray(windows).reshape(-1, weights.shape[0])
    y = flat @ weights
    y += bias
    return y.reshape(len(x), -1, len(bias))


def iq_input(data, task):
    if task not in LABELS:
        raise ValueError("未知识别任务")
    z = np.asarray(data, dtype=np.complex64).reshape(-1, LENGTH)
    x = np.stack((z.real, z.imag), axis=-1)
    if task == "modulation":
        power = np.square(x).sum(axis=(1, 2), keepdims=True) / LENGTH
        x /= np.sqrt(np.maximum(power, 1e-20))
    return x


def scores(x, model):
    stem, blocks, fc, bias = model
    x = np.maximum(_conv(x, stem), 0)
    # MaxPool width 3, stride 2. After ReLU zero padding is equivalent to -inf.
    padded = np.pad(x, ((0, 0), (1, 1), (0, 0)))
    x = np.maximum.reduce([padded[:, i:i+x.shape[1]:2] for i in range(3)])
    for first, second, skip in blocks:
        branch = _conv(np.maximum(_conv(x, first), 0), second)
        x = np.maximum(branch + (_conv(x, skip) if skip else x), 0)
    return x.mean(axis=1) @ fc + bias


def predict_logits(data, task, folder):
    if data.shape != (LENGTH,) or not np.iscomplexobj(data) or not np.isfinite(data).all() or not np.any(data):
        raise ValueError("需要 1024 点有效复数 I/Q 信号")
    model = load_model(folder, task)
    with threadpool_limits(limits=1, user_api="blas"):
        out = scores(iq_input(data, task), model)[0]
    if not np.isfinite(out).all():
        raise ValueError("无效信号或模型")
    return out.astype(np.float64)


def rank_logits(logits, task):
    p = np.exp(logits - logits.max())
    return sorted(zip(LABELS[task], p / p.sum()), key=lambda x: -x[1])


def predict(data, task, folder):
    return rank_logits(predict_logits(data, task, folder), task)
