from pathlib import Path
import ctypes as C
import json
import threading
import time

import numpy as np
import pytest
from scipy.signal import lfilter

from usrp_studio.coordinator import Coordinator
from usrp_studio.dsp import StreamingDecimator, WaveformStream, conversion_filter, generate_waveform
from usrp_studio.labview_compat import DEFAULT_PN_SEED, continuous_pn_waveform
from usrp_studio.network import TxWorker, WorkerClient, WorkerServer
from usrp_studio.plan import Plan, short_demo, FORMATS, hardware_rate
from usrp_studio.radio import ComplexDouble, DeviceInfo, NIRadio, RadioError, Timestamp, discover_devices


def test_standard_plan():
    tasks = Plan().tasks()
    assert len(tasks) == 360
    assert len({t['task_hash'] for t in tasks}) == 360
    assert sum(t['duration'] for t in tasks) == 7200
    for task in tasks:
        assert task['hardware_rate'] / (task['sps'] * task['hardware_rate']/task['rate']) == task['rate']/16


@pytest.mark.parametrize('changes', [dict(duration=float('nan')), dict(repetitions=0),
    dict(rates=[20000,20000]), dict(gains={'1':{'tx':None,'rx':0}}), dict(sps=1)])
def test_invalid_plan(changes):
    with pytest.raises(ValueError):
        Plan(**changes).validate()


def test_streaming_decimation_has_no_chunk_seams():
    rng = np.random.default_rng(17)
    samples = rng.normal(size=50003)+1j*rng.normal(size=50003)
    expected = lfilter(conversion_filter(), [1], samples)[::10]
    converter = StreamingDecimator(10)
    chunks = []
    start = 0
    for count in [1,11,4093,17,20000,25881]:
        chunks.append(converter.process(samples[start:start+count]))
        start += count
    assert start == len(samples)
    np.testing.assert_allclose(np.concatenate(chunks), expected, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize('modulation', list(FORMATS))
def test_generated_waveforms_preserve_rates_and_peak(modulation):
    p = Plan(modulations=[modulation], rates=[20000], distances=[1], repetitions=1)
    task = p.tasks()[0]
    waveform = generate_waveform(task, 11)
    assert waveform.dtype == np.complex128
    assert len(waveform) % (16*10) == 0
    assert np.isfinite(waveform).all()
    assert 0 < np.max(abs(waveform)) <= task['tx_peak'] + 1e-12


@pytest.mark.parametrize('modulation',list(FORMATS))
def test_pn20_streaming_is_bounded_and_has_no_chunk_seams(modulation):
    task=Plan(pn_order=20,rates=[20000],modulations=[modulation],distances=[1],repetitions=1).tasks()[0]
    whole=WaveformStream(task,9182).read(100003)
    stream=WaveformStream(task,9182)
    chunks=[stream.read(n) for n in (1,159,32768,7,67068)]
    np.testing.assert_allclose(np.concatenate(chunks),whole,rtol=1e-12,atol=1e-12)
    assert np.max(abs(whole))<=task['tx_peak']+1e-12
    assert len(stream.pending)<task['sps']*10
    assert stream.labels.nbytes == (1 << 20)-1+task['filter_span']


@pytest.mark.parametrize('modulation', ['QPSK', '64QAM'])
def test_transmitter_matches_original_period_across_wrap(modulation):
    task = Plan(rates=[400000], modulations=[modulation], distances=[1]).tasks()[0]
    period = continuous_pn_waveform(modulation, task['rate']).y
    stream = WaveformStream(task)
    blocks = [stream.read(47), stream.read(len(period)-49), stream.read(17)]
    expected = np.concatenate((period, period[:15]))
    np.testing.assert_allclose(np.concatenate(blocks), expected, atol=2e-15, rtol=0)


@pytest.fixture
def server():
    worker = TxWorker(speed=100, lease_seconds=3)
    server = WorkerServer(worker, '127.0.0.1', 0, 'integration-secret-123').start()
    yield server
    server.close()


def settings(tmp_path, **extra):
    return {'backend':'simulation', 'rx_device':'sim-rx','rx_antenna':'RX2',
        'output_dir':str(tmp_path),'simulation_speed':100,'settle_seconds':.001,
        'save_hardware':True,'auto_confirm_simulation':True, **extra}


def client(server):
    return WorkerClient('127.0.0.1', server.port, 'integration-secret-123')


@pytest.mark.parametrize('rate,actual',[(20000,200000),(100000,1000000),
    (250000,250000),(500000,500000),(2000000,2000000)])
def test_entered_rates_use_exact_clock_divisors_or_tenfold_conversion(rate,actual):
    assert hardware_rate(rate)==actual
    task=Plan(rates=[rate],distances=[1],modulations=['QPSK']).tasks()[0]
    assert task['hardware_rate']==actual


def test_custom_rates_and_added_formats_capture_and_resume_with_correct_files(tmp_path,server):
    plan=Plan(rates=[100000,250000,500000],modulations=['32PSK','64PSK','256QAM'],
        distances=[1],repetitions=1,duration=.02)
    events=[];coordinator=Coordinator(plan,client(server),settings(tmp_path),events.append)
    coordinator.run();assert coordinator.state=='completed'
    captures=[e for e in events if e['kind']=='completed'];assert len(captures)==9
    for capture in captures:
        data=np.load(Path(capture['folder'])/capture['metadata']['baseband_filename'])
        assert data.shape==(round(plan.duration*capture['task']['rate']),)
        assert np.isfinite(data).all()
        assert capture['metadata']['baseband_rate_sps']==capture['task']['rate']
        if capture['task']['rate']==100000:
            assert (Path(capture['folder'])/'hardware_1000k_with_prefix.npy').is_file()
    events.clear();coordinator=Coordinator(plan,client(server),settings(tmp_path),events.append)
    coordinator.run();assert coordinator.state=='completed'
    assert len([e for e in events if e['kind']=='completed' and e['skipped']])==9


def test_network_sweep_resume_and_corruption_detection(tmp_path, server):
    p=short_demo(); p.duration=.02
    events=[]
    c=Coordinator(p,client(server),settings(tmp_path),events.append)
    c.run()
    assert c.state=='completed', events[-2:]
    completions=[e for e in events if e['kind']=='completed']
    assert len(completions)==18
    assert server.worker.status()['state']=='stopped'
    for e in completions:
        folder=Path(e['folder'])
        receipt=json.loads((folder/'receipt.json').read_text(encoding='utf-8'))
        data=np.load(folder/receipt['metadata']['baseband_filename'])
        assert data.shape==(round(p.duration*e['task']['rate']),)
        assert receipt['metadata']['simulated'] is True
        assert receipt['metadata']['pn_initial_state_seed'] == DEFAULT_PN_SEED
        assert receipt['metadata']['normalized'] is False
        assert receipt['metadata']['hardware_samples_including_prefix']==round(p.duration*e['task']['hardware_rate'])+(240 if e['task']['rate']==20000 else 0)
    events.clear()
    c=Coordinator(p,client(server),settings(tmp_path),events.append);c.run()
    assert c.state=='completed'
    assert len([e for e in events if e['kind']=='completed' and e['skipped']])==18
    datafile=next(Path(completions[0]['folder']).glob('baseband*.npy'))
    with datafile.open('r+b') as stream:
        stream.seek(-1,2);value=stream.read(1);stream.seek(-1,2);stream.write(bytes([value[0]^1]))
    events.clear()
    c=Coordinator(p,client(server),settings(tmp_path),events.append);c.run()
    assert c.state=='completed'
    assert len([e for e in events if e['kind']=='completed' and not e['skipped']])==1


def test_network_rejects_wrong_secret_and_stale_task(server):
    wrong=WorkerClient('127.0.0.1',server.port,'wrong-secret-123')
    with pytest.raises(RuntimeError,match='密钥'):
        wrong.call('/health')
    task=short_demo().tasks()[0]
    body={'task':task,'attempt_id':'test-attempt-0001','seed':1}
    first=client(server).call('/prepare',body)
    assert first['state']=='prepared'
    assert client(server).call('/prepare',body)['attempt_id']==first['attempt_id']
    with pytest.raises(RuntimeError,match='当前任务'):
        client(server).call('/start',{'attempt_id':'another-attempt','task_hash':task['task_hash']})
    client(server).call('/stop',{'attempt_id':body['attempt_id'],'task_hash':task['task_hash']})


def test_watchdog_stops_transmission_without_heartbeat():
    worker=TxWorker(speed=100,lease_seconds=.2)
    task=short_demo().tasks()[0]
    body={'task':task,'attempt_id':'watchdog-attempt','seed':1}
    try:
        worker.prepare(body)
        worker.start({'attempt_id':body['attempt_id'],'task_hash':task['task_hash']})
        deadline=time.monotonic()+3
        while time.monotonic()<deadline and worker.state!='failed':
            time.sleep(.03)
        assert worker.state=='failed'
        assert not worker.thread.is_alive()
        assert worker.radio.closed
    finally:worker.close()


def test_stop_does_not_create_success_receipt(tmp_path, server):
    p=short_demo();p.rates=[20000];p.modulations=['QPSK'];p.duration=2
    events=[]
    c=None
    def event(e):
        events.append(e)
        if e['kind']=='progress':c.stop()
    c=Coordinator(p,client(server),settings(tmp_path,simulation_speed=1),event)
    c.run()
    assert c.state=='stopped'
    receipts=list(tmp_path.rglob('receipt.json'))
    assert len(receipts)==1
    assert json.loads(receipts[0].read_text(encoding='utf-8'))['status']=='failed'
    assert server.worker.state=='stopped'


def test_distance_gate_is_required(tmp_path,server):
    p=short_demo();p.rates=[400000];p.modulations=['BPSK'];p.distances=[1,5];p.duration=.01
    gates=[];c=None
    def event(e):
        if e['kind']=='state' and e['state']=='distance':
            gates.append(e['distance']);c.resume()
    c=Coordinator(p,client(server),settings(tmp_path,auto_confirm_simulation=False),event)
    c.run()
    assert c.state=='completed'
    assert gates==[1,5]


class FakeFunction:
    def __init__(self, function=lambda *args:0):self.function=function
    def __call__(self,*args):return self.function(*args)


class FakeNI:
    def __init__(self):
        self.closed=False
        names=['OpenTxSession','OpenRxSession','CloseSession','Initiate','Abort','Commit',
               'ConfigureSignal','ConfigureNumberOfSamples','FetchRxDataComplexDouble',
               'WriteTxDataComplexDouble','GetError','GetAttributeString']
        for name in names:setattr(self,'niUSRP_'+name,FakeFunction())
        self.niUSRP_OpenRxSession.function=lambda device,reset,pointer:setattr(pointer._obj,'value',7) or 0
        def configure(session,channel,rate,freq,gain,antenna,actual_rate,actual_freq,actual_gain):
            actual_rate._obj.value=rate;actual_freq._obj.value=freq;actual_gain._obj.value=gain
            return 0
        self.niUSRP_ConfigureSignal.function=configure


def test_ni_abi_types_and_rate_readback():
    lib=FakeNI();radio=NIRadio('rx','192.168.10.8',library=lib)
    task=short_demo().tasks()[0]
    readback=radio.configure(task,'RX2')
    assert readback['actual_rate']==200000
    assert C.sizeof(ComplexDouble)==16 and C.sizeof(Timestamp)==16
    assert lib.niUSRP_FetchRxDataComplexDouble.argtypes[2]==C.c_int64
    assert lib.niUSRP_OpenRxSession.argtypes[1]==C.c_uint16
    assert radio.session.value==7
    radio.close()


def test_ni_coerced_rate_fails_instead_of_relabelling():
    lib=FakeNI()
    original=lib.niUSRP_ConfigureSignal.function
    def changed(*args):
        result=original(*args);args[-3]._obj.value=195312.5;return result
    lib.niUSRP_ConfigureSignal.function=changed
    radio=NIRadio('rx','192.168.10.8',library=lib)
    with pytest.raises(RadioError,match='调整'):
        radio.configure(short_demo().tasks()[0],'RX2')
    assert radio.closed


def test_ni_discovery_uses_verified_struct_without_opening_session():
    lib=type('DiscoveryLibrary',(),{})()
    def found(size,devices,count):
        assert size==32
        devices[0].address=b'192.168.10.8'
        devices[0].serial=b'TEST-DEVICE'
        count._obj.value=1
        return 0
    lib.niUSRP_FindDevices_Fast=FakeFunction(found)
    assert C.sizeof(DeviceInfo)==384
    assert discover_devices(library=lib)==[{'address':'192.168.10.8','serial':'TEST-DEVICE'}]


@pytest.mark.parametrize('dtype',[np.complex64,np.complex128])
def test_complete_record_exports_preserve_source_and_tail(tmp_path,dtype):
    from usrp_studio.data_tools import export_iq
    path=tmp_path/'record.npy'
    rng=np.random.default_rng(82)
    data=(rng.normal(size=1027)+1j*rng.normal(size=1027)).astype(dtype)
    np.save(path,data)
    original=path.read_bytes()
    out=export_iq(path,tmp_path,'npy',block_size=128)
    assert out['samples']==1027 and Path(out['output'])!=path and path.read_bytes()==original
    result=np.load(out['output'],allow_pickle=False)
    assert result.dtype==data.dtype
    np.testing.assert_array_equal(result,data)
    csv=Path(export_iq(path,tmp_path,'csv',block_size=81)['output'])
    assert csv.read_text().splitlines()[0]=='I,Q'
    i,q=np.loadtxt(csv,delimiter=',',skiprows=1,unpack=True)
    np.testing.assert_array_equal((i+1j*q).astype(dtype),data)
    out=export_iq(path,tmp_path,'npy',32,3)
    z=np.load(out['output'])
    assert z.dtype==np.complex64
    np.testing.assert_array_equal(z,np.round(data.astype(np.complex128),3).astype(np.complex64))
    out=export_iq(path,tmp_path,'csv',64,5)
    assert Path(out['output'])!=csv
    assert all(len(s.split('.')[-1])==5 for s in Path(out['output']).read_text().splitlines()[1].split(','))
    assert path.read_bytes()==original


def test_export_failure_keeps_existing_files(tmp_path):
    from usrp_studio.data_tools import export_iq
    path=tmp_path/'record.npy'
    np.save(path,np.array([1j,2j,complex(np.nan,1)]))
    for kind in ('npy','csv'):
        with pytest.raises(ValueError,match='非有限'):
            export_iq(path,tmp_path,kind,block_size=2)
        assert list(tmp_path.iterdir())==[path]


def test_worker_presence_requires_actual_discovery(monkeypatch):
    found=[]
    monkeypatch.setattr('usrp_studio.network.discover_devices',lambda _:found)
    worker=TxWorker(backend='ni',device='192.168.11.10')
    server=WorkerServer(worker,'127.0.0.1',0,'test-only-token').start()
    try:
        client=WorkerClient('127.0.0.1',server.port,'test-only-token')
        assert client.call('/health')['device']==worker.device
        assert client.call('/device-status')['present'] is False
        found.append({'address':worker.device})
        assert client.call('/device-status')['present'] is True
        assert worker.radio is None
    finally:server.close()
