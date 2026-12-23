"""Archived 0.2.6 feature engineering and MLP baseline, for comparison only."""
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.fft import fft
from usrp_studio.labview_compat import root_raised_cosine_taps

LENGTH = 1024
MODS = ("BPSK", "QPSK", "8PSK", "16PSK", "16QAM", "64QAM")
EMITTERS = tuple(f"T{i}" for i in range(3, 11))
LABELS = {"modulation": MODS, "emitter": EMITTERS}
TAPS = root_raised_cosine_taps().astype(np.float32)


def features(data, task):
    """Return one feature vector per non-overlapping block. Never use neighbours or tags."""
    z = np.asarray(data, dtype=np.complex64).reshape(-1, LENGTH)
    power = np.mean(abs(z)**2, axis=1)
    z = z / np.sqrt(np.maximum(power[:, None], 1e-20))
    amp = abs(z)
    cols = [amp.std(1), amp.max(1), abs(z.mean(1)), (amp**4).mean(1)]
    if task == "emitter":
        # Preserve gain and offset, and separate phase drift from the BPSK sign.
        cols.append(np.log(np.maximum(power, 1e-20)))
        for lag in (1, 2, 4, 8, 16, 32, 64):
            c = (z[:, lag:] * z[:, :-lag].conj()).mean(1)
            cols.extend([c.real, c.imag])
        d = np.diff(z, axis=1)
        for order in range(3):
            cols.append(np.log(np.maximum(np.mean(abs(d)**2, axis=1), 1e-16)))
            d = np.diff(d, axis=1)
        spec = abs(fft(z, axis=1))**2
        for lo, hi in [(48, 64), (64, 128), (128, 256), (256, 512)]:
            cols.append(np.log(np.maximum(spec[:, lo:hi].mean(1) + spec[:, -hi:-lo].mean(1), 1e-16)))
        squared = z*z
        for lag in (2, 16, 32, 64, 128, 256):
            c = (squared[:, lag:] * squared[:, :-lag].conj()).mean(1)
            cols.extend([abs(c), np.angle(c)])
        # BPSK squared carrier tone, with sub-bin phase slope from two half windows.
        spectrum = abs(fft(squared, axis=1))
        k = spectrum.argmax(1)
        k = np.where(k >= 512, k - LENGTH, k)
        mixed = squared * np.exp((-2j*np.pi/LENGTH)*k[:, None]*np.arange(LENGTH))
        halves = mixed.reshape(-1, 2, 512).mean(2)
        offset = k + np.angle(halves[:, 1]*halves[:, 0].conj()) / np.pi
        cols.extend([offset, spectrum.max(1)/LENGTH, abs(mixed.mean(1))])
        base = z * np.exp((-1j*np.pi/LENGTH)*offset[:, None]*np.arange(LENGTH))
        base *= np.exp(-.5j*np.angle((base**2).mean(1)))[:, None]
        cols.extend([base.imag.std(1), abs(base.imag).mean(1), abs(base.imag).max(1)])
    elif task == "modulation":
        # Symbol clock from the cyclic envelope. Match the pulse only inside this block.
        envelope = (amp**2).reshape(-1, 64, 16).mean(1)
        phase = np.argmax(envelope @ np.cos(2*np.pi/16*np.subtract.outer(np.arange(16), np.arange(16))).astype('f'), axis=1)
        centers = phase[:, None] + np.arange(32, 992, 16)
        windows = np.lib.stride_tricks.sliding_window_view(z, len(TAPS), axis=1)
        y = np.einsum("ijk,k->ij", windows[np.arange(len(z))[:, None], centers-32], TAPS)
        y /= np.maximum(np.sqrt(np.mean(abs(y)**2, axis=1, keepdims=True)), 1e-10)
        a = abs(y)
        cols.extend([a.std(1), a.min(1), a.max(1), (a**4).mean(1), (a**6).mean(1)])
        for edge in np.arange(.2, 1.7, .1):
            cols.append((a < edge).mean(1))
        unit = y / np.maximum(a, 1e-8)
        diff = unit[:, 1:] * unit[:, :-1].conj()
        for order in (2, 4, 8, 16):
            cols.extend([abs((diff**order).mean(1)), abs(fft(unit**order, n=128, axis=1)).max(1)/60])
        # Constellation ring error, insensitive to a common scale and carrier phase.
        for levels in (4, 8):
            v = np.arange(1, levels, 2)
            radii = np.sqrt(np.unique(np.add.outer(v*v, v*v)) / (2*(levels**2-1)/3))
            err = np.min(abs(a[:, :, None] - radii.astype('f')), axis=-1)
            cols.extend([err.mean(1), (err**2).mean(1)])
    else:
        raise ValueError("未知识别任务")
    return np.stack(cols, axis=1).astype("f")


@lru_cache(maxsize=2)
def load_model(folder, task):
    path = Path(folder) / (task + ".npz")
    if not path.is_file():
        raise ValueError("未找到模型文件 " + path.name)
    with np.load(path, allow_pickle=False) as file:
        model = dict(file)
    if tuple(model["labels"]) != LABELS[task]:
        raise ValueError("模型类别与当前版本不一致")
    return model


def scores(x, model):
    h = np.clip((x - model["mean"]) / model["scale"], -8, 8)
    for i in range(3):
        h = h @ model[f"w{i}"] + model[f"b{i}"]
        if i < 2:
            h = np.maximum(h, 0)
    return h


