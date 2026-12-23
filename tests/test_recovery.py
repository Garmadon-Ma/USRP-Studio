import numpy as np
import pytest
from scipy.signal import lfilter

from usrp_studio.dsp import rrc, constellation
from usrp_studio.plan import Plan
from usrp_studio.recovery import recover_constellation


def channel_fixture(modulation,rate):
    rng=np.random.default_rng(719)
    task=Plan(rates=[rate],modulations=[modulation],distances=[1]).tasks()[0]
    points=constellation(modulation)
    symbols=rng.choice(points,size=4096)
    impulses=np.zeros(len(symbols)*16,dtype=complex);impulses[::16]=symbols
    pulse=lfilter(rrc(16,4,.5),[1.],impulses)
    # Independent message, fractional delay and sample-clock mismatch.
    pos=517.37+np.arange(32768)*1.00002
    clean=np.interp(pos,np.arange(len(pulse)),pulse)
    cfo=rate/16*.0047
    clean*=.003*np.exp(1j*(.71+2*np.pi*cfo*np.arange(len(clean))/rate))
    noise=(rng.normal(size=len(clean))+1j*rng.normal(size=len(clean)))
    data=clean+noise*np.sqrt(np.mean(abs(clean)**2)/2/10**(25/10))
    return task,data,cfo


@pytest.mark.parametrize('rate',[20000,400000,1000000])
@pytest.mark.parametrize('modulation',list(Plan().modulations))
def test_fractional_timing_and_carrier_recovery_without_pn_reference(rate,modulation):
    task,data,cfo=channel_fixture(modulation,rate)
    original=data.copy()
    result=recover_constellation(data,rate,task)
    assert result.locked,result
    assert abs(result.frequency_offset_hz-cfo)<rate/16*.0005
    assert result.decision_error_rms<.09
    assert len(result.symbols)>1900
    np.testing.assert_array_equal(data,original)
    # Measured symbol scatter remains: no projection onto ideal points.
    distances=abs(result.symbols[:,None]-constellation(modulation))
    assert np.count_nonzero(np.min(distances,axis=1)>1e-6)>.99*len(result.symbols)


@pytest.mark.parametrize('modulation',list(Plan().modulations))
def test_noise_and_tone_cannot_claim_synchronization(modulation):
    task=Plan(rates=[400000],modulations=[modulation],distances=[1]).tasks()[0]
    for seed in range(4):
        rng=np.random.default_rng(seed)
        noise=rng.normal(size=32768)+1j*rng.normal(size=32768)
        assert not recover_constellation(noise,400000,task).locked
    tone=np.exp(2j*np.pi*177*np.arange(32768)/400000)
    assert not recover_constellation(tone,400000,task).locked


def test_wrong_modulation_and_invalid_input_do_not_report_lock():
    task,data,cfo=channel_fixture('QPSK',400000)
    for modulation in ('8PSK','16PSK','16QAM','64QAM'):
        assert not recover_constellation(data,400000,{**task,'modulation':modulation}).locked
    for invalid in (np.zeros(8192),np.ones(32),np.full(8192,np.nan)):
        assert not recover_constellation(invalid,400000,task).locked

def test_segment_without_context_or_valid_signal_has_no_constellation():
    from usrp_studio.recovery import recover_segment
    task,data,_=channel_fixture("QPSK",400000)
    for context in (data[:1024],np.zeros(8192),np.random.default_rng(97).normal(size=8192)):
        out=recover_segment(context,0,1024,400000,task)
        assert not out.locked and not len(out.symbols)
