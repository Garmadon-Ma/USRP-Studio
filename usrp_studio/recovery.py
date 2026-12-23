"""Recover measured I/Q with the original LabVIEW PSK and QAM reset paths."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .labview_compat import (
    CoarseFrequencyCorrection, ComplexWaveform, FineFrequencyCorrection, MaxEye,
    NormalPSKDetector, QAMDetector, TruncatedMatchedFilter, compensate_symbol_gain,
    eye_offset, format_constellation, fractional_shift, measure_iq_impairments,
    root_raised_cosine_taps, symbol_map, truncate_display_transient,
)
from .plan import FORMATS


@dataclass
class RecoveryResult:
    symbols: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=complex))
    transitions: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=complex))
    recovered: ComplexWaveform | None = None
    locked: bool = False
    frequency_offset_hz: float = 0.
    timing_offset_samples: float = 0.
    decision_error_rms: float = float('inf')
    reason: str = '数据不足'


def _demodulate_frame(data, rate, task):
    modulation = task['modulation']
    sps = task['sps']
    order = FORMATS[modulation]
    qam = modulation.endswith('QAM')
    symbol_rate = rate/sps
    taps = root_raised_cosine_taps(sps, task['filter_span'], task['alpha'])

    if qam and order >= 128:
        coarse_signal, coarse_hz = data, 0.
    else:
        coarse_signal, coarse_hz = CoarseFrequencyCorrection(rate).process(data)
    filtered = TruncatedMatchedFilter(taps).process(coarse_signal)

    if not qam and order >= 8:
        offset = eye_offset(filtered, sps, len(taps))
        alignment = offset+sps if offset < 1 else offset
        shifted = fractional_shift(filtered, alignment)
        initial_symbols = shifted[:len(shifted)//sps*sps:sps]
    else:
        cropped, offset, integer_offset, alignment = MaxEye(sps, len(taps)).process(filtered)
        if qam:
            shifted = fractional_shift(filtered, alignment)
            initial_symbols = shifted[:len(shifted)//sps*sps:sps]
            initial_symbols = compensate_symbol_gain(initial_symbols, symbol_map(modulation))
        else:
            initial_symbols = cropped[integer_offset::sps]

    fine_signal, fine_hz = FineFrequencyCorrection(modulation, symbol_rate).process(initial_symbols)
    if qam:
        decisions, detector_hz = QAMDetector(modulation, symbol_rate).process(fine_signal)
    else:
        decisions, detector_hz, _ = NormalPSKDetector(modulation, symbol_rate).process(fine_signal)
    frequency = coarse_hz + fine_hz + detector_hz

    # As in MT Demodulate, return to the original oversampled I/Q and apply
    # timing, total CFO, matched filtering and residual decision calibration.
    shifted = fractional_shift(data, alignment)
    samples = np.arange(len(shifted))
    rotated = shifted*np.exp(-2j*np.pi*frequency*samples/rate)
    aligned = TruncatedMatchedFilter(taps).process(rotated)
    aligned = aligned[:len(aligned)//sps*sps]
    measured = aligned[::sps]
    compared = min(len(decisions), len(measured))
    calibration = measure_iq_impairments(measured[:compared], decisions[:compared], symbol_rate)
    if calibration.gain <= 0:
        raise ValueError('恢复波形能量为零')
    phase = calibration.phase_radians + 2*np.pi*calibration.frequency_hz/rate*np.arange(len(aligned))
    recovered = aligned*np.exp(-1j*phase)/calibration.gain
    error = np.sqrt(np.mean(abs(recovered[:compared*sps:sps]-decisions[:compared])**2)
                    / np.mean(abs(decisions[:compared])**2))
    return ComplexWaveform(0., 1./rate, recovered), frequency+calibration.frequency_hz, alignment, float(error)


def recover_constellation(data, rate, task, *, single_preview=False):
    """Render one preview window with the original Rx default Reset=True."""
    data = np.asarray(data, dtype=complex)[-32768:]
    sps = task['sps']
    # A standalone inference file can contain just 64 symbols. Keep the same
    # demodulator and lock checks, without padding or repeating that segment.
    minimum = 64 if single_preview else 128
    if len(data) < sps*minimum or not np.isfinite(data).all():
        return RecoveryResult()
    if np.mean(abs(data)**2) < 1e-18:
        return RecoveryResult(reason='未检测到有效接收功率')
    try:
        with np.errstate(invalid='raise', divide='raise'):
            recovered, frequency, timing, error = _demodulate_frame(data, rate, task)
    except (ValueError, FloatingPointError, np.linalg.LinAlgError):
        return RecoveryResult(reason='当前波形无法同步')
    if not np.isfinite(recovered.y).all():
        return RecoveryResult(reason='当前波形无法同步')
    display = truncate_display_transient(recovered, sps, task['filter_span'])
    (i, q), (xi, xq) = format_constellation(display, sps)
    order = FORMATS[task['modulation']]
    # This quality indicator is Studio UI metadata. It does not alter samples.
    limit = min(.25, .65*np.sin(np.pi/order)) if task['modulation'].endswith('PSK') else .18
    symbols = i+1j*q
    occupied = len(np.unique(np.argmin(
        abs(symbols[:, None]-symbol_map(task['modulation'])), axis=1)))
    locked = error < limit and occupied >= max(2, int(np.ceil(order*.6)))
    return RecoveryResult(symbols, xi+1j*xq, recovered, bool(locked), frequency, timing, error,
                          '同步已锁定' if locked else '未锁定，请检查发射、调制参数或信噪比')


def recover_segment(context, start, length, rate, task, *, single_preview=False):
    """Synchronize the continuous window once and exclude the filter margins."""
    if not 0 <= start < start + length <= len(context) <= 32768:
        raise ValueError("切片范围无效")
    result = recover_constellation(context, rate, task, single_preview=single_preview)
    if not result.locked:
        return RecoveryResult(reason=result.reason)
    # The matched filter compensates group delay. Account for the display
    # prefix and fractional timing shift when locating measured symbol centers.
    sps = task["sps"]
    first = result.timing_offset_samples + (task["filter_span"] // 2) * sps
    positions = first + np.arange(len(result.symbols)) * sps
    symbols = result.symbols[(positions >= start) & (positions < start + length)]
    if not len(symbols):
        return RecoveryResult()
    return RecoveryResult(symbols=symbols, locked=True, reason=result.reason,
                          frequency_offset_hz=result.frequency_offset_hz,
                          timing_offset_samples=result.timing_offset_samples,
                          decision_error_rms=result.decision_error_rms)
