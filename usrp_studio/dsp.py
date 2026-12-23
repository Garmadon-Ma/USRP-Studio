"""Stateful DSP. All saved baseband samples retain their measured amplitude."""
from __future__ import annotations

import numpy as np
from scipy.signal import firwin, kaiserord, lfilter, upfirdn

from .labview_compat import continuous_pn_labels, root_raised_cosine_taps as rrc, symbol_map as constellation


def conversion_filter():
    count, beta = kaiserord(90, 5000/100000)
    count = int(np.ceil((count-1)/20))*20+1
    return firwin(count, 7500, fs=200000, window=("kaiser", beta))


def generate_waveform(task, seed=1):
    """Materialize one period through the same path as the transmitter."""
    stream = WaveformStream(task, seed)
    return stream.read(stream.period*stream.factor)


class WaveformStream:
    """Cycle the original PN period using byte labels and block pulse shaping."""

    def __init__(self, task, seed=1):
        # The original continuous BB VI uses a fixed PN initial state.
        self.sps = task['sps']
        self.span = task['filter_span']
        self.labels = continuous_pn_labels(task['modulation'], task['pn_order'], self.span)
        self.points = constellation(task['modulation'])
        self.taps = rrc(self.sps, self.span, task['alpha'])
        self.period = (len(self.labels)-self.span)*self.sps
        self.position = 0
        self.factor = task['hardware_rate']//task['rate']
        self.interp = conversion_filter()*self.factor if self.factor>1 else np.array([1.])
        self.interp_state = np.zeros(len(self.interp)-1, dtype=np.complex128)
        self.pending = np.empty(0, dtype=np.complex128)
        rrc_bound = max(np.sum(abs(self.taps[i::self.sps])) for i in range(self.sps))
        interp_bound = max(np.sum(abs(self.interp[i::self.factor])) for i in range(self.factor))
        self.scale = min(1., task['tx_peak']/(rrc_bound*interp_bound))

    def _shape(self, count):
        output = np.empty(count, dtype=complex)
        done = 0
        while done < count:
            size = min(count-done, self.period-self.position)
            symbol, offset = divmod(self.position, self.sps)
            stop = symbol+self.span+(offset+size+self.sps-1)//self.sps
            # The retained period starts after span symbols. Those samples
            # provide all the history needed to reproduce its first FIR output.
            chunk = upfirdn(self.taps, self.points[self.labels[symbol:stop]], up=self.sps)
            start = self.span*self.sps+offset
            output[done:done+size] = chunk[start:start+size]
            done += size
            self.position = (self.position+size) % self.period
        return output

    def read(self, count):
        if count <= 0:
            return np.empty(0, dtype=complex)
        if self.factor == 1:
            return self._shape(count)*self.scale
        if len(self.pending)<count:
            base_count = (count-len(self.pending)+self.factor-1)//self.factor
            shaped = self._shape(base_count)
            expanded = np.zeros(len(shaped)*self.factor, dtype=complex)
            expanded[::self.factor] = shaped
            hardware, self.interp_state = lfilter(self.interp, [1.], expanded, zi=self.interp_state)
            self.pending = np.concatenate((self.pending, hardware*self.scale))
        result = self.pending[:count].copy()
        self.pending = self.pending[count:]
        return result


class StreamingDecimator:
    def __init__(self, factor):
        if factor not in (1, 10):
            raise ValueError("支持1或10倍抽取")
        self.factor = factor
        self.taps = conversion_filter() if factor == 10 else np.array([1.])
        self.state = np.zeros(len(self.taps)-1, dtype=np.complex128)
        self.seen = 0

    @property
    def warmup(self):
        return len(self.taps)-1

    @property
    def delay(self):
        return (len(self.taps)-1)//2

    def process(self, data):
        if self.factor == 1:
            return np.asarray(data)
        filtered, self.state = lfilter(self.taps, [1.], data, zi=self.state)
        start = (-self.seen) % self.factor
        self.seen += len(data)
        return filtered[start::self.factor]


def matched_preview(data, task):
    """Matched filter and integer timing estimate only; no carrier recovery.

    This is a preview, never labelled a recovered/decoded stream or EVM result.
    """
    data = np.asarray(data)
    filtered = lfilter(rrc(task["sps"], task["filter_span"], task["alpha"]), [1.], data)
    trim = task["filter_span"]*task["sps"]
    filtered = filtered[trim:]
    if len(filtered) < 2*task["sps"]:
        return np.empty(0, complex)
    candidates = [filtered[offset::task["sps"]] for offset in range(task["sps"])]
    return max(candidates, key=lambda a: float(np.mean(abs(a)**2)))
