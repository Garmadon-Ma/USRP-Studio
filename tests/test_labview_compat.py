"""Source-graph regression checks; these are not NI runtime equivalence tests."""
import cmath
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from usrp_studio.labview_compat import (
    CoarseFrequencyCorrection, ComplexWaveform, DEFAULT_PN_SEED, FineFrequencyCorrection, GaloisPN,
    MaxEye, NormalPSKDetector, PN_POLYNOMIALS, QAMDetector, TruncatedMatchedFilter,
    continuous_pn_waveform, eye_offset, format_constellation, fractional_shift,
    map_bits_lsb, measure_iq_impairments, root_raised_cosine_taps, symbol_map,
    truncate_display_transient,
)


def diagram(name):
    path = Path(__file__).parent / 'reference' / (name + '.py')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.reference


@pytest.mark.parametrize('order', [5, 9, 13, 14, 16, 20, 31])
@pytest.mark.parametrize('seed', [0, 1, DEFAULT_PN_SEED, 0xffffffff])
def test_pn_matches_extracted_galois_diagram(order, seed):
    expected = diagram('pn_diagram')(257, order, seed, True, PN_POLYNOMIALS[order])
    pn = GaloisPN(order, seed)
    np.testing.assert_array_equal(pn.read(257), expected.output_bit_stream)
    assert pn.state == expected.seed_out
    assert 0 <= pn.state <= 0xffffffff


def test_pn_reset_and_frame_boundaries_preserve_the_original_state():
    whole = GaloisPN(13).read(8191)
    pn = GaloisPN(13)
    chunks = [pn.read(n) for n in (3, 100, 0, 33, 400, 1000)]
    # The original zero-length call resets, even without reset=True.
    np.testing.assert_array_equal(np.concatenate(chunks[3:]), GaloisPN(13).read(1433))
    pn = GaloisPN(13)
    np.testing.assert_array_equal(np.concatenate([pn.read(3), pn.read(4096), pn.read(4092)]), whole)
    np.testing.assert_array_equal(pn.read(512, reset=True), whole[:512])


@pytest.mark.parametrize('sps,span', [(4,2), (16,4), (16,8), (32,4)])
@pytest.mark.parametrize('alpha', [0., .25, .5, 1., .5*(1-2e-8), .5*(1+2e-8)])
def test_rrc_matches_original_derivative_and_scaling(sps, span, alpha):
    reference = diagram('rrc_diagram')(sps, span, alpha).filter_coefficients
    actual = root_raised_cosine_taps(sps, span, alpha)
    np.testing.assert_allclose(actual, reference, rtol=2e-13, atol=2e-15)
    assert len(actual) == sps*span+1
    np.testing.assert_array_equal(actual, actual[::-1])


def test_rrc_retains_original_finite_span_energy():
    taps = root_raised_cosine_taps(16, 4, .5)
    assert np.sum(taps*taps) == pytest.approx(.9989594163192019)
    assert not np.isclose(np.sum(taps*taps), 1)


def test_constellation_keeps_measured_symbols_and_transitions():
    data = np.array([.13+.72j, .2+.64j, -.61+.11j, -.2-.36j, .52-.31j])
    symbols, transition = format_constellation(ComplexWaveform(1., .001, data), 2)
    np.testing.assert_array_equal(symbols[0], [.13, -.61, .52])
    np.testing.assert_array_equal(symbols[1], [.72, .11, -.31])
    np.testing.assert_array_equal(transition[0]+1j*transition[1], data)


@pytest.mark.parametrize('name,order', [
    ('BPSK', 2), ('QPSK', 4), ('8PSK', 8), ('16PSK', 16),
    ('32PSK', 32), ('64PSK', 64),
])
def test_psk_points_match_original_label_to_phase_graph(name, order):
    gray = [0]
    while len(gray) < order:
        gray += [len(gray) + label for label in reversed(gray)]
    expected = diagram('psk_map_diagram')(gray).symbol_map
    np.testing.assert_allclose(symbol_map(name), expected, atol=2e-15, rtol=0)


@pytest.mark.parametrize('order,side', [(16, 4), (64, 8), (256, 16)])
def test_qam_points_match_original_serpentine_label_graph(order, side):
    gray = [0]
    while len(gray) < order:
        gray += [len(gray) + label for label in reversed(gray)]
    if order == 16:
        labels = [[14, 15, 13, 12], [10, 11, 9, 8], [2, 3, 1, 0], [6, 7, 5, 4]]
    else:
        labels = [gray[start:start+side] for start in range(0, order, side)]
        for row in range(0, side, 2):
            labels[row].reverse()
    expected = diagram('qam_map_diagram')(labels).symbol_map
    np.testing.assert_allclose(symbol_map(f'{order}QAM'), expected, atol=2e-15, rtol=0)


def test_bits_are_lsb_first_and_incomplete_symbol_remains_unused():
    values, tail = map_bits_lsb([0, 0, 1, 0, 1, 0, 1, 1], '8PSK')
    np.testing.assert_array_equal(values, symbol_map('8PSK')[[4, 2]])
    np.testing.assert_array_equal(tail, [1, 1])


@pytest.mark.parametrize('span', [4, 5])
def test_display_truncation_keeps_saved_waveform_and_time_fields(span):
    samples = np.arange(256) + 1j
    wave = ComplexWaveform(12.0, 1/400000, samples)
    display = truncate_display_transient(wave, 16, span)
    np.testing.assert_array_equal(display.y, samples[32:])
    np.testing.assert_array_equal(wave.y, samples)
    assert (display.t0, display.dt) == (wave.t0, wave.dt)


@pytest.mark.parametrize('offset', [543.25, -682.5])
def test_coarse_correction_holds_estimate_and_preserves_phase_between_frames(offset):
    rate = 20000
    increment = 2*np.pi*offset/rate
    tone = np.exp(1j*(0.3 + np.arange(127)*increment))
    correction = CoarseFrequencyCorrection(rate)
    first, estimated = correction.process(tone[:43])
    assert estimated == pytest.approx(offset)
    np.testing.assert_allclose(first, np.exp(0.3j), atol=2e-13)

    changed_tone = tone[43:] * np.exp(1j*np.arange(84)*0.01)
    second, estimated = correction.process(changed_tone, reset=False)
    assert estimated == pytest.approx(offset)
    np.testing.assert_allclose(second, np.exp(1j*(0.3+np.arange(84)*0.01)), atol=2e-13)
    reset, estimated = correction.process(changed_tone)
    assert estimated == pytest.approx(offset+0.01*rate/(2*np.pi))
    np.testing.assert_allclose(reset, changed_tone[0], atol=2e-13)


def test_matched_filter_drops_integer_delay_only_on_reset_and_supports_flush():
    data = np.arange(17) + 1j*np.arange(17)[::-1]
    taps = [1., 2., 3., 4.]
    convolution = np.convolve(data, taps)
    matched = TruncatedMatchedFilter(taps)
    first = matched.process(data[:7])
    second = matched.process(data[7:], reset=False)
    np.testing.assert_allclose(np.concatenate((first, second)), convolution[1:17])
    np.testing.assert_allclose(matched.process(data, flush=True), convolution[1:18])


@pytest.mark.parametrize('modulation,width,points', [
    ('QPSK', 2, [1+1j, -1+1j, 1-1j, -1-1j]),
    ('16QAM', 4, [3-1j, 1-1j, -3-1j, -1-1j, 3-3j, 1-3j, -3-3j, -1-3j,
                   3+1j, 1+1j, -3+1j, -1+1j, 3+3j, 1+3j, -3+3j, -1+3j]),
])
def test_continuous_tx_matches_reflected_prefix_fir_and_period_tail(modulation, width, points):
    order, sps, span, rate = 5, 8, 4, 400000
    period = (2**order-1)*sps
    bits = diagram('pn_diagram')(((2**order-1)+span)*width, order, DEFAULT_PN_SEED,
                                 True, PN_POLYNOMIALS[order]).output_bit_stream
    labels = [sum(bits[start+bit]*2**bit for bit in range(width))
              for start in range(0, len(bits), width)]
    points = np.asarray(points)/max(map(abs, points))
    symbols = points[labels]
    taps = diagram('rrc_diagram')(sps, span, .5).filter_coefficients
    # For span=4 the source graph reflects three symbols and removes 5*SPS
    # after causal filtering. Its zero-insert VI includes trailing zeros.
    extended = np.concatenate((symbols[:3][::-1], symbols))
    zero_inserted = np.zeros(len(extended)*sps, dtype=complex)
    zero_inserted[::sps] = extended
    modulated = np.convolve(zero_inserted, taps)[5*sps:len(zero_inserted)]
    actual = continuous_pn_waveform(modulation, rate, sps=sps, span=span, pn_order=order)
    assert actual.t0 == 0
    assert actual.dt == 1/rate
    assert len(actual.y) == period
    np.testing.assert_allclose(actual.y, modulated[-period:], atol=2e-15, rtol=0)


def test_eye_offset_matches_original_oscillator_recurrence():
    rng = np.random.default_rng(624)
    data = rng.normal(size=701) + 1j*rng.normal(size=701)
    waveform = data[64:]
    harmonic = 0j
    phase = 1+0j
    step = cmath.exp(-2j*np.pi/16)
    for i, sample in enumerate(waveform):
        window = 1-abs((2*i-len(waveform))/len(waveform))
        harmonic += phase * window * abs(sample)**2
        phase *= step
    expected = (-cmath.phase(harmonic) % (2*np.pi))*16/(2*np.pi)
    assert eye_offset(data, 16, 65) == pytest.approx(expected, abs=2e-13)


def test_max_eye_buffers_tail_and_accumulates_alignment_until_reset():
    data = np.zeros(2048, dtype=complex)
    data[::16] = 1 + 1j
    eye = MaxEye(16, 65)
    first, offset, index, alignment = eye.process(data[:1024])
    assert (offset, index, alignment) == pytest.approx((16, 16, 16))
    np.testing.assert_array_equal(first, data[:1000])
    second, offset, index, alignment = eye.process(data[1024:], reset=False)
    assert (offset, index, alignment) == pytest.approx((8, 8, 16))
    np.testing.assert_array_equal(second, data[1000:2024])
    reset, *_ = eye.process(data[1024:])
    np.testing.assert_array_equal(reset, first)


@pytest.mark.parametrize('modulation', ['BPSK', 'QPSK', '8PSK', '16PSK', '16QAM', '64QAM', '256QAM'])
def test_fine_frequency_decision_feedback_recovers_small_residual_drift(modulation):
    rng = np.random.default_rng(54)
    points = symbol_map(modulation)
    reference = rng.choice(points, 701)
    gain = 1 if modulation.endswith('QAM') else .42
    rate, offset = 25000, -47.5
    samples = reference * gain * np.exp(2j*np.pi*offset/rate*np.arange(len(reference)))
    fine = FineFrequencyCorrection(modulation, rate)
    first, estimate = fine.process(samples[:375])
    second, held = fine.process(samples[375:], reset=False)
    assert estimate == pytest.approx(offset, abs=1e-11)
    assert held == estimate
    np.testing.assert_allclose(np.concatenate((first, second)), reference, atol=2e-13, rtol=0)


def test_iq_impairments_matches_linear_phase_fit_and_quadratic_drift_report():
    decisions = np.resize(symbol_map('16QAM'), 101)
    rate = 25000
    indices = np.arange(len(decisions))
    gain, phase, slope, quadratic = .32, -.7, .15, .001
    received = gain*decisions*np.exp(1j*(phase + slope*indices + quadratic*indices**2))
    result = measure_iq_impairments(received, decisions, rate)
    assert result.phase_radians == pytest.approx(phase - quadratic*100*99/6)
    assert result.frequency_hz == pytest.approx((slope + quadratic*100)*rate/(2*np.pi))
    assert result.gain == pytest.approx(gain)
    assert result.frequency_drift_hz == pytest.approx(quadratic*rate*len(indices)/np.pi)


def test_normal_psk_detector_tracks_phase_and_continues_forward_history():
    points = symbol_map('8PSK')
    reference = np.concatenate(([points[0]], np.random.default_rng(190).choice(points, 511)))
    phase = .21
    data = reference * (.47*np.exp(1j*phase))
    detector = NormalPSKDetector('8PSK', 25000)
    decisions, frequency, angle = detector.process(data[:200])
    np.testing.assert_array_equal(decisions, reference[:200])
    assert frequency == pytest.approx(0, abs=1e-12)
    assert angle == pytest.approx(phase)
    assert detector.count == 400
    decisions, frequency, angle = detector.process(data[200:], reset=False)
    np.testing.assert_array_equal(decisions, reference[200:])
    assert frequency == pytest.approx(0, abs=1e-12)
    assert angle == pytest.approx(phase)
    assert detector.count == 712


@pytest.fixture(scope='module')
def ni_native_vectors():
    path = Path(__file__).parent/'reference'/'modulation_native_vectors.npz'
    with np.load(path, allow_pickle=False) as vectors:
        yield vectors


def test_same_rate_fractional_shift_matches_ni_native(ni_native_vectors):
    data = ni_native_vectors['shift_input']
    for i, offset in enumerate(ni_native_vectors['shift_offsets']):
        np.testing.assert_allclose(fractional_shift(data, offset), ni_native_vectors[f'shift_{i}'],
                                   atol=3e-15, rtol=0)
    np.testing.assert_array_equal(fractional_shift(data, 0.), data)


@pytest.mark.parametrize('modulation', ['16QAM', '64QAM', '256QAM'])
def test_qam_detector_matches_ni_reset_and_continuation(modulation, ni_native_vectors):
    data = ni_native_vectors[f'{modulation}_input']
    detector = QAMDetector(modulation, 25000)
    first, frequency_0 = detector.process(data[:180])
    second, frequency_1 = detector.process(data[180:], reset=False)
    np.testing.assert_array_equal(np.concatenate((first, second)),
                                  ni_native_vectors[f'{modulation}_decisions'])
    np.testing.assert_allclose([frequency_0, frequency_1], ni_native_vectors[f'{modulation}_frequency'],
                               atol=1e-11, rtol=0)
