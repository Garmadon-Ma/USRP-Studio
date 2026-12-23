"""Python implementations being checked against the original NI VI diagrams.

This module does not import or call LabVIEW.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import floor

import numpy as np
from scipy.signal import lfilter, upfirdn

from .plan import FORMATS


# Exact array constant from mod_GF2 Primative Poly LUT.vi, indexed by PN order.
# Source SHA256: 012f916f8eea3e048c5dcdb62493b6a2ed84f2fe4fa275bbbb7e981ab34e3cdf
PN_POLYNOMIALS = (0, 1, 3, 3, 3, 5, 3, 3, 29, 17, 9, 5, 83, 27, 43, 3,
                  45, 9, 39, 39, 9, 5, 3, 33, 27, 9, 71, 39, 9, 5, 83, 9)
DEFAULT_PN_SEED = 0xD6BF7DF2


def symbol_map(modulation):
    """Original normal-PSK / square-QAM label-to-complex map.

    NI PSK uses a pi/M rotation for every order. NI square QAM follows the
    original serpentine Gray table (16-QAM rotates it by eight entries) and
    normalizes its maximum radius, rather than its average energy, to one.
    """
    if not isinstance(modulation, str) or modulation not in FORMATS:
        raise ValueError('不支持的调制方式')
    order = FORMATS[modulation]
    indices = np.arange(order, dtype=np.int64)
    gray = indices ^ (indices >> 1)
    result = np.empty(order, dtype=np.complex128)
    if modulation.endswith('PSK'):
        result[gray] = np.exp(1j*np.pi*(2*indices+1)/order)
        return result
    side = int(np.sqrt(order))
    if order == 16:
        gray = np.roll(gray, 8)
    labels = gray.reshape(side, side).copy()
    labels[::2] = labels[::2, ::-1]
    rows, columns = np.indices((side, side))
    center = (side-1)/2
    values = columns-center + 1j*(center-rows)
    values /= np.max(abs(values))
    result[labels.ravel()] = values.ravel()
    return result


def map_bits_lsb(bits, modulation):
    """Return the original LSB-first mapped symbols and the unused suffix."""
    points = symbol_map(modulation)
    width = len(points).bit_length()-1
    bits = np.asarray(bits)
    if bits.ndim != 1 or np.any((bits != 0) & (bits != 1)):
        raise ValueError('输入必须是一维0/1比特流')
    count = len(bits)//width*width
    labels = _pack_labels(bits[:count], width)
    return points[labels], bits[count:].astype(np.int8, copy=True)


def _pack_labels(bits, width):
    labels = np.zeros(len(bits)//width, dtype=np.uint8)
    for bit in range(width):
        labels |= bits[bit::width].astype(np.uint8) << bit
    return labels


class GaloisPN:
    """Direct port of the original 'Shift Primative Seeds' Galois diagram.

    The feedback test is bit *order*, followed by polynomial XOR, the original
    degenerate-seed guard, output of bit 0, and a wrapping U32 left shift.
    Calling with zero bits resets the state, just as the original VI does.
    """
    def __init__(self, order, seed=DEFAULT_PN_SEED):
        if type(order) is not int or not 5 <= order <= 31:
            raise ValueError('PN 阶数须为5到31的整数')
        if type(seed) is not int or not 0 <= seed <= 0xffffffff:
            raise ValueError('PN 初始状态须为32位无符号整数')
        self.order = order
        self.initial_seed = seed
        self.state = seed
        self.polynomial = PN_POLYNOMIALS[order]

    def read(self, count, *, reset=False):
        if type(count) is not int or count < 0:
            raise ValueError('比特数必须为非负整数')
        if reset or count == 0:
            self.state = self.initial_seed
        bits = np.empty(count, dtype=np.int8)
        state, polynomial = self.state, self.polynomial
        feedback, mask = 1 << self.order, (1 << self.order) - 1
        for i in range(count):
            if state & feedback:
                state ^= polynomial
                if state & mask == 0:
                    state = polynomial
            bits[i] = state & 1
            state = (state + state) & 0xffffffff
        self.state = state
        return bits


def root_raised_cosine_taps(sps=16, span=4, alpha=.5):
    """Port of mod_Filter Taps - Square Root Raised Cosine.vi.

    Uses the original 1e-7 denominator guard, its derivative expression near
    the pole, symmetric construction, and sqrt(1/SPS) scaling. No subsequent
    unit-energy normalization is applied by this *leaf* function.
    """
    if type(sps) is not int or sps <= 0 or type(span) is not int or span <= 0:
        raise ValueError('每符号点数和滤波长度必须为正整数')
    if not np.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('滚降系数须在0到1之间')
    t = np.arange(sps * span // 2 + 1, dtype=float) / sps
    d = 4 * alpha * t
    denominator = 1 - d * d
    near_pole = abs(denominator) <= 1e-7
    h = np.empty_like(t)
    ordinary = ~near_pole
    a = np.pi * t[ordinary]
    h[ordinary] = ((1-alpha) * np.sinc((1-alpha)*t[ordinary])
                   + (4*alpha/np.pi) * np.cos((1+alpha)*a)) / denominator[ordinary]
    if np.any(near_pole):
        a = np.pi * t[near_pole]
        numerator = ((1+alpha)*np.sin((1+alpha)*a)
                     + np.pi/(4*alpha) * (np.sin((1-alpha)*a)
                     - a*(1-alpha)*np.cos((1-alpha)*a))/(a*a))
        h[near_pole] = numerator / (2*d[near_pole])
    h *= np.sqrt(1.0/sps)
    return np.concatenate((h[1:][::-1], h))


@dataclass(frozen=True)
class ComplexWaveform:
    """The original complex-cluster contract: t0, dt and oversampled Y."""
    t0: float
    dt: float
    y: np.ndarray

    def __post_init__(self):
        values = np.asarray(self.y, dtype=np.complex128)
        if values.ndim != 1:
            raise ValueError('复数波形 Y 必须是一维数组')
        if not np.isfinite(self.t0) or not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError('波形时间参数无效')
        object.__setattr__(self, 'y', values)


def format_constellation(waveform: ComplexWaveform, samples_per_symbol: int):
    """Format aligned recovered samples into symbol and oversampled XY series.

    Corresponds to MT Format Constellation; this operation performs no timing,
    carrier correction, gain normalization or nearest-point substitution.
    The caller must provide the time-aligned recovered oversampled waveform.
    """
    if type(samples_per_symbol) is not int or samples_per_symbol <= 0:
        raise ValueError('每符号采样点数必须为正整数')
    symbols = waveform.y[::samples_per_symbol]
    return ((symbols.real, symbols.imag), (waveform.y.real, waveform.y.imag))


def truncate_display_transient(waveform: ComplexWaveform, sps, filter_span):
    """The supplied subTruncateFilterCplxClstr.vi removes this prefix only.

    Its t0/dt fields are passed through unchanged. The untruncated recovered
    waveform remains the input for the original Recovered saving branch.
    """
    count = (filter_span//2)*sps
    return ComplexWaveform(waveform.t0, waveform.dt, waveform.y[count:])


def continuous_pn_waveform(modulation, rate, *, sps=16, span=4, alpha=.5, pn_order=13):
    """Generate the single period retained by both original continuous BB VIs."""
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError('采样率无效')
    taps = root_raised_cosine_taps(sps, span, alpha)
    period_symbols = (1 << pn_order) - 1
    symbols = symbol_map(modulation)[continuous_pn_labels(modulation, pn_order, span)]

    # mod_Filter Symbols prepends reflected symbols on reset. Its zero insertion
    # leaves SPS-1 zeros after the last symbol, and the FIR returns that length.
    prefix_symbols = ((len(taps)//sps) >> 1) + 1
    extended = np.concatenate((symbols[:prefix_symbols][::-1], symbols))
    filtered_length = len(extended)*sps
    filtered = upfirdn(taps, extended, up=sps)
    cutoff = prefix_symbols*sps + len(taps)//2
    modulated = filtered[cutoff:filtered_length]
    # Continuous BB generation selects the last period after MT Modulate.
    return ComplexWaveform(0., 1./rate, modulated[-period_symbols*sps:].copy())


@lru_cache(maxsize=4)
def continuous_pn_labels(modulation, pn_order, span):
    width = FORMATS[modulation].bit_length()-1
    period = (1 << pn_order) - 1
    bits = GaloisPN(pn_order).read((period+span)*width)
    labels = _pack_labels(bits, width)
    labels.flags.writeable = False
    return labels


def _adjacent_phase_increment(data):
    return float(np.angle(np.mean(data[1:] * data[:-1].conjugate())))


def _rotate_frame(data, phase, increment):
    corrected = data * np.exp(1j*(phase + increment*np.arange(len(data))))
    return corrected, float((phase + increment*len(data)) % (2*np.pi))


class CoarseFrequencyCorrection:
    """Port of phase differentiator -> complex mean -> polar phase.

    The original reset=False branch holds the previous estimate and carries
    the oscillator phase between frames. It does not run an FFT estimator.
    """
    def __init__(self, rate):
        if not np.isfinite(rate) or rate <= 0:
            raise ValueError('采样率无效')
        self.rate = rate
        self.offset = 0.0
        self.phase = 0.0
        self.started = False

    def process(self, data, *, reset=True):
        data = np.asarray(data, dtype=np.complex128)
        if data.ndim != 1 or len(data) < 2 or not np.isfinite(data).all():
            raise ValueError('频偏估计需要至少两个有效复数样本')
        if reset or not self.started:
            self.offset = -_adjacent_phase_increment(data) * self.rate/(2*np.pi)
            self.phase = 0.0
        increment = 2*np.pi*self.offset/self.rate
        output, self.phase = _rotate_frame(data, self.phase, increment)
        self.started = True
        return output, -self.offset


def _qam_corner_decisions(points):
    """Select the outer QAM points used for hard decisions above the radius threshold."""
    radii = abs(points)
    ordered = np.sort(radii)
    if len(points) >= 128:
        corner = points[np.argmax(radii)]
        fourth_nearest = np.argsort(abs(points-corner), kind='stable')[3]
        outer_radius = radii[fourth_nearest]
    else:
        outer_radius = ordered[-12] if len(points) == 64 else ordered[-1]
    # Threshold 1D Array returns the first index of this exact radius.
    first = np.searchsorted(ordered, outer_radius, side='left')
    inner_radius = ordered[first-1] if first else 0.
    threshold = (outer_radius + inner_radius)/2
    return points[radii > threshold], threshold


class FineFrequencyCorrection:
    """Original PSK/QAM decision-directed residual-frequency estimator."""

    def __init__(self, modulation, symbol_rate):
        if not np.isfinite(symbol_rate) or symbol_rate <= 0:
            raise ValueError('符号率无效')
        self.points = symbol_map(modulation)
        self.rate = symbol_rate
        self.is_qam = modulation.endswith('QAM')
        self.outer_points, self.threshold = (
            _qam_corner_decisions(self.points) if self.is_qam else (self.points, np.inf)
        )
        self.phase = 0.
        self.increment = 0.
        self.started = False

    def process(self, symbols, *, reset=True):
        symbols = np.asarray(symbols, dtype=np.complex128)
        if symbols.ndim != 1 or len(symbols) < 2 or not np.isfinite(symbols).all():
            raise ValueError('细频偏估计需要至少两个有效符号')
        if not self.is_qam:
            # mod_Complex Variance actually computes mean squared magnitude.
            power = np.mean(abs(symbols)**2)
            if power == 0:
                raise ValueError('PSK 符号能量为零')
            symbols = symbols * np.sqrt(np.mean(abs(self.points)**2)/power)
        if reset or not self.started:
            phasor = 1+0j
            errors = np.empty_like(symbols)
            for i, symbol in enumerate(symbols):
                aligned = phasor.conjugate()*symbol
                candidates = self.outer_points if abs(aligned) > self.threshold else self.points
                decision = candidates[np.argmin(abs(aligned-candidates))]
                error = decision.conjugate()*symbol
                errors[i] = error
                if error == 0:
                    raise ValueError('判决反馈遇到零幅度符号')
                phasor = error/abs(error)
            self.increment = -_adjacent_phase_increment(errors)
            self.phase = 0.
        output, self.phase = _rotate_frame(symbols, self.phase, self.increment)
        self.started = True
        return output, -self.increment*self.rate/(2*np.pi)


class NormalPSKDetector:
    """Normal PSK detector with empty synchronization sequence.

    The forward pass carries nine phase errors across calls. On reset the
    reverse pass revises the latter half of the decisions and keeps the
    forward phase history for the next frame.
    """

    def __init__(self, modulation, symbol_rate):
        if not isinstance(modulation, str) or not modulation.endswith('PSK'):
            raise ValueError('此判决器仅支持普通 PSK')
        if not np.isfinite(symbol_rate) or symbol_rate <= 0:
            raise ValueError('符号率无效')
        self.points = symbol_map(modulation)
        self.rate = symbol_rate
        self.history = None
        self.error_sum = 0j
        self.count = 0

    def _decide(self, samples, history, error_sum, count, forward_decisions=None):
        output = np.empty_like(samples)
        phasor = 0j
        for i, symbol in enumerate(samples):
            phasor = sum(history)
            error_sum += sum(history[5:]).conjugate() * sum(history[:4])
            count += 1
            if forward_decisions is not None and i > len(samples)/2:
                decision = forward_decisions[i]
            else:
                aligned = (phasor * (error_sum/count)).conjugate()*symbol
                decision = self.points[np.argmin(abs(aligned-self.points))]
            output[i] = decision
            history[1:] = history[:-1]
            history[0] = decision.conjugate()*symbol
        return output, error_sum, count, phasor

    def process(self, samples, *, reset=True):
        samples = np.asarray(samples, dtype=np.complex128)
        if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all():
            raise ValueError('PSK 判决需要有效符号')
        power = np.mean(abs(samples)**2)
        if power == 0:
            raise ValueError('PSK 符号能量为零')
        normalized = samples*np.sqrt(np.mean(abs(self.points)**2)/power)
        reset = reset or self.history is None
        if reset:
            first_error = self.points[0].conjugate()*normalized[0]
            if first_error == 0:
                raise ValueError('PSK 判决的初始符号幅度为零')
            self.history = np.full(9, first_error/abs(first_error))
            self.error_sum = 0j
            self.count = 0
        decisions, self.error_sum, self.count, phasor = self._decide(
            normalized, self.history, self.error_sum, self.count)
        if reset:
            reversed_decisions, _, self.count, _ = self._decide(
                samples[::-1], self.history[::-1].copy(), self.error_sum.conjugate(),
                self.count, decisions[::-1])
            decisions = reversed_decisions[::-1].copy()
            phasor = sum(self.history)
        frequency = float(np.angle(self.error_sum) * self.rate/(2*np.pi*5))
        return decisions, frequency, float(np.angle(phasor))


class QAMDetector:
    """Port of symbolDetect for the original QAM configuration without sync words."""

    def __init__(self, modulation, symbol_rate):
        self.points = symbol_map(modulation)
        self.outer_points, self.threshold = _qam_corner_decisions(self.points)
        self.rate = symbol_rate
        self.feedback = np.exp(-1/.6329575614929199)
        self.history = np.ones(17, dtype=complex)
        self.error = 0j
        self.count = 0

    def _decide(self, samples, history, error, count, *, reverse=False):
        decisions = np.empty_like(samples)
        previous = 0j
        forward = [1-self.feedback]
        reverse_coeffs = [1, -self.feedback]
        for i, sample in enumerate(samples):
            history, _ = lfilter(forward, reverse_coeffs, history, zi=[self.feedback*previous])
            previous = history[-1]
            recent = sum(history[:8])
            older = sum(history[9:][::-1])
            differential = recent*older.conjugate()
            count += 1
            mean = (error + differential/abs(differential))/count
            error = mean/abs(mean)
            phasor = (recent + older + history[8])*mean
            aligned = sample*phasor.conjugate()/abs(phasor)
            candidates = self.outer_points if not reverse and abs(aligned) > self.threshold else self.points
            delta = aligned-candidates
            decision = candidates[np.argmin(delta.real**2+delta.imag**2)]
            decisions[i] = decision
            residual = sample*decision.conjugate()
            history[1:] = history[:-1]
            history[0] = residual/abs(residual)
        return decisions, history, error, count

    def process(self, samples, *, reset=True):
        samples = np.asarray(samples, dtype=complex)
        if samples.ndim != 1 or not len(samples) or not np.isfinite(samples).all() or np.any(samples == 0):
            raise ValueError('QAM 判决需要有效的非零符号')
        reset = reset or not self.count
        if reset:
            self.history.fill(1)
            self.error = 0j
            self.count = 0
        samples = compensate_symbol_gain(samples, self.points)
        decisions, self.history, self.error, self.count = self._decide(
            samples, self.history, self.error, self.count)
        if reset:
            decisions, history, _, _ = self._decide(
                samples[::-1], self.history[::-1], self.error.conjugate(), 0, reverse=True)
            self.history = history[::-1].copy()
            decisions = decisions[::-1].copy()
        return decisions, float(np.angle(self.error)*self.rate/(2*np.pi*9))


def compensate_symbol_gain(samples, points):
    power = np.mean(abs(samples)**2)
    if power <= 0 or not np.isfinite(power):
        raise ValueError('符号能量无效')
    return samples*np.sqrt(np.mean(abs(points)**2)/power)


@lru_cache(maxsize=1)
def _fractional_coefficients():
    phases, length = 128, 13
    x = np.arange(phases*length+1)/(phases*length)
    beta = .1102*(1+2*length*phases)*2.285*(.6-.3927083333333368)*2*np.pi/phases
    return np.sinc(x*length)*np.i0(beta*np.sqrt(1-x*x))/np.i0(beta)


def fractional_shift(data, offset):
    """Same-rate reset path of MT Resample, used by the original demodulators."""
    if abs(offset) <= 1e-9:
        return data
    whole = floor(offset)
    fraction = offset-whole
    taps = _fractional_coefficients()
    indices = np.arange(13)*128

    def half(phase):
        i = floor(phase)
        weight = phase-i
        left = taps[indices+i]
        return left + weight*(taps[indices+i+1]-left)

    left = half(fraction*128)
    right = half((1-fraction)*128) if fraction else np.zeros(13)
    weights = np.concatenate((left[::-1], right))
    first = whole-12
    if first < 0:
        data = np.pad(data, (-first, 0))
    else:
        data = data[first:]
    return np.convolve(data, weights[::-1], 'valid') if len(data) >= len(weights) else data[:0]


class TruncatedMatchedFilter:
    """Causal FIR and reset-time delay removal from mod_Truncate FIR Filter."""

    def __init__(self, taps):
        self.taps = np.asarray(taps, dtype=np.float64).copy()
        if self.taps.ndim != 1 or not len(self.taps) or not np.isfinite(self.taps).all():
            raise ValueError('匹配滤波系数无效')
        self.delay = (len(self.taps)-1)//2
        self.state = np.zeros(len(self.taps)-1, dtype=np.complex128)

    def process(self, data, *, reset=True, flush=False):
        data = np.asarray(data, dtype=np.complex128)
        if data.ndim != 1:
            raise ValueError('输入必须是一维复数波形')
        if reset:
            self.state.fill(0)
        if flush:
            data = np.pad(data, (0, self.delay))
        if not len(data):
            return data
        filtered, self.state = lfilter(self.taps, [1.0], data, zi=self.state)
        return filtered[self.delay if reset else 0:]


def eye_offset(data, sps, tap_count):
    """Shared triangle-windowed first harmonic of power in both Max Eye VIs."""
    if type(sps) is not int or sps <= 0 or type(tap_count) is not int or tap_count < 0:
        raise ValueError('定时恢复参数无效')
    data = np.asarray(data, dtype=np.complex128)
    if data.ndim != 1:
        raise ValueError('输入必须是一维复数波形')
    data = data[tap_count//sps*sps:]
    if not len(data):
        return 0.
    n = np.arange(len(data))
    window = 1 - abs(2*n/len(data) - 1)
    power = data.real**2 + data.imag**2
    harmonic = np.dot(window*power, np.exp(-2j*np.pi*(n % sps)/sps))
    return float((-np.angle(harmonic) % (2*np.pi)) * sps/(2*np.pi))


class MaxEye:
    """Integer timing branch used by the original normal BPSK/QPSK demodulator."""

    def __init__(self, sps, tap_count):
        self.sps = sps
        self.tap_count = tap_count
        self.tail = np.empty(0, dtype=np.complex128)
        self.alignment = 0.
        self.next_offset = 0.

    def process(self, data, *, reset=True):
        data = np.asarray(data, dtype=np.complex128)
        if not reset:
            data = np.concatenate((self.tail, data))
        offset = eye_offset(data, self.sps, self.tap_count)
        if offset < 1:
            offset += self.sps
        integer_offset = round(offset)
        last_index = len(data) - integer_offset - 1
        boundary = integer_offset + (last_index//self.sps)*self.sps
        split = max(0, round(boundary - self.sps/2))
        self.tail = data[split:].copy()
        self.alignment = offset if reset else self.alignment + offset - self.next_offset
        self.next_offset = self.sps - ((split - offset) % self.sps)
        return data[:split], offset, integer_offset, self.alignment


@dataclass(frozen=True)
class IQCalibration:
    frequency_hz: float
    phase_radians: float
    gain: float
    frequency_drift_hz: float


def measure_iq_impairments(received, decisions, symbol_rate):
    """Fit the original PSK/QAM residual phase trend and RMS gain ratio."""
    received = np.asarray(received, dtype=np.complex128)
    decisions = np.asarray(decisions, dtype=np.complex128)
    if (received.ndim != 1 or received.shape != decisions.shape or len(received) < 3
            or not np.isfinite(received).all() or not np.isfinite(decisions).all()
            or not np.isfinite(symbol_rate) or symbol_rate <= 0):
        raise ValueError('幅相校准需要至少三个匹配的有效符号和正符号率')
    phase = np.unwrap(np.angle(received * decisions.conjugate()))
    indices = np.arange(len(received), dtype=float)
    intercept, slope = np.polynomial.polynomial.polyfit(indices, phase, 1)
    _, _, quadratic = np.polynomial.polynomial.polyfit(indices, phase, 2)
    corrected, _ = _rotate_frame(received, -intercept, -slope)
    reference_rms = np.sqrt(np.mean(abs(decisions)**2))
    if reference_rms == 0:
        raise ValueError('幅相校准参考符号能量为零')
    gain = np.sqrt(np.mean(abs(corrected)**2))/reference_rms
    return IQCalibration(float(slope*symbol_rate/(2*np.pi)), float(intercept),
                         float(gain), float(quadratic*symbol_rate*len(received)/np.pi))
