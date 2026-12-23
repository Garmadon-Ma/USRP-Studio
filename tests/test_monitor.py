import threading
import time

import pytest

from usrp_studio.monitor import LiveMonitor
from usrp_studio.plan import Plan
from usrp_studio.radio import NIRadio, SimulationRadio
from test_engine import FakeNI


@pytest.mark.parametrize('rate',[20000,400000,1000000])
def test_monitor_is_receive_only_continuous_and_closes_on_owner_thread(rate,tmp_path):
    owners=[]
    roles=[]
    starts=[]
    events=[]
    ready=threading.Event()
    class OwnedRadio(SimulationRadio):
        def start_rx(self,total):
            assert threading.current_thread() is owners[0]
            starts.append(total);super().start_rx(total)
        def receive(self,*args):
            assert threading.current_thread() is owners[0]
            return super().receive(*args)
        def close(self):
            assert threading.current_thread() is owners[0]
            super().close()
    def factory(backend,role,**kwargs):
        owners.append(threading.current_thread());roles.append(role)
        return OwnedRadio(role,**kwargs)
    def event(value):
        events.append(value)
        if sum(e['kind']=='preview' for e in events)>=2:ready.set()
    task=Plan(rates=[rate],modulations=['QPSK'],distances=[1]).tasks()[0]
    monitor=LiveMonitor(task,{'backend':'simulation','rx_device':'sim-rx','rx_antenna':'RX2','simulation_speed':10,'output_dir':str(tmp_path)},event,factory)
    monitor.start()
    try:assert ready.wait(3),events
    finally:monitor.close()
    assert roles==['rx'] and starts==[None]
    previews=[e for e in events if e['kind']=='preview']
    assert len(previews)>=2 and all(8<=len(e['data'])<=32768 and e['rate']==rate for e in previews)
    assert monitor.closed and not monitor.thread.is_alive()
    assert events[-1]['close_confirmed'] is True and events[-1]['state']=='stopped'
    assert not list(tmp_path.iterdir())


def test_continuous_ni_mode_and_monitor_failure_releases_receiver():
    lib=FakeNI();calls=[]
    lib.niUSRP_ConfigureNumberOfSamples.function=lambda session,finite,count:calls.append((finite,count)) or 0
    radio=NIRadio('rx','192.168.10.8',library=lib)
    radio.start_rx(None);radio.close()
    assert calls==[(0,32768)]
    class FailedRadio(SimulationRadio):
        def receive(self,*args):raise RuntimeError('injected RX failure')
    finished=threading.Event()
    monitor=LiveMonitor(Plan().tasks()[0],{'backend':'simulation','rx_device':'sim-rx','rx_antenna':'RX2'},
        lambda e:finished.set() if e['kind']=='monitor_status' and e['state']=='failed' else None,
        factory=lambda backend,role,**kwargs:FailedRadio(role,**kwargs))
    monitor.start()
    try:assert finished.wait(2)
    finally:monitor.close()
    assert monitor.state=='failed' and monitor.closed and monitor.radio.closed
