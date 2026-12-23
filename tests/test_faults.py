import ctypes as C
import json
from pathlib import Path
import threading

import pytest

from usrp_studio.coordinator import Coordinator
from usrp_studio.network import TxWorker, WorkerClient, WorkerServer
from usrp_studio.plan import short_demo
from usrp_studio.radio import NIRadio, RadioError, SimulationRadio
from test_engine import FakeNI, settings


@pytest.fixture
def fault_server():
    worker=TxWorker(speed=100,lease_seconds=3)
    server=WorkerServer(worker,'127.0.0.1',0,'fault-test-secret-123').start()
    yield server
    server.close()


def connection(server):
    return WorkerClient('127.0.0.1',server.port,'fault-test-secret-123')


def one_task():
    plan=short_demo()
    plan.rates=[400000]
    plan.modulations=['QPSK']
    plan.duration=.1
    return plan


def test_unexpected_tx_stop_cannot_be_saved_as_success(tmp_path,fault_server):
    events=[]
    interrupted=False
    def event(value):
        nonlocal interrupted
        events.append(value)
        if value['kind']=='progress' and not interrupted:
            interrupted=True
            fault_server.worker.stop()
    coordinator=Coordinator(one_task(),connection(fault_server),settings(tmp_path),event)
    coordinator.run()
    assert interrupted
    assert coordinator.state=='failed'
    assert not any(e['kind']=='completed' for e in events)
    receipts=list(tmp_path.rglob('receipt.json'))
    assert len(receipts)==1
    assert json.loads(receipts[0].read_text(encoding='utf-8'))['status']=='failed'


def test_start_ack_for_another_attempt_is_rejected(tmp_path,fault_server):
    real=connection(fault_server)
    class WrongAck:
        def call(self,path,payload=None):
            result=real.call(path,payload)
            if path=='/start':result={**result,'attempt_id':'different-attempt'}
            return result
    events=[]
    coordinator=Coordinator(one_task(),WrongAck(),settings(tmp_path),events.append)
    coordinator.run()
    assert coordinator.state=='failed'
    assert not any(e['kind']=='preview' for e in events)
    assert fault_server.worker.radio.closed


def test_ni_session_owner_survives_request_thread_and_owns_all_driver_calls():
    owner=[]
    calls=[]
    class ThreadBoundRadio(SimulationRadio):
        def __init__(self,*args,**kwargs):
            super().__init__(*args,**kwargs)
            owner.append(threading.current_thread())
        def verify(self,operation):
            assert threading.current_thread() is owner[0]
            calls.append(operation)
        def configure(self,*args):
            self.verify('configure');return super().configure(*args)
        def write(self,*args,**kwargs):
            self.verify('write');return super().write(*args,**kwargs)
        def close(self):
            self.verify('close');super().close()
    def factory(backend,role,**kwargs):return ThreadBoundRadio(role,**kwargs)
    worker=TxWorker(backend='ni',factory=factory,speed=100)
    task=one_task().tasks()[0]
    body={'task':task,'attempt_id':'thread-owner-attempt','seed':1}
    identity={'attempt_id':body['attempt_id'],'task_hash':task['task_hash']}
    errors=[]
    def request():
        try:worker.prepare(body)
        except Exception as exc:errors.append(exc)
    request_thread=threading.Thread(target=request)
    try:
        request_thread.start();request_thread.join(2)
        assert not request_thread.is_alive() and not errors
        assert owner[0].is_alive()
        worker.start(identity)
        assert worker.stop(identity)['stop_confirmed'] is True
        assert {'configure','write','close'}.issubset(calls)
    finally:worker.close()
    assert not owner[0].is_alive()


def test_manual_pause_is_not_auto_confirmed_by_simulation(tmp_path):
    coordinator=Coordinator(one_task(),None,settings(tmp_path))
    entered=threading.Event()
    coordinator.on_event=lambda event:entered.set() if event['kind']=='state' else None
    thread=threading.Thread(target=coordinator.wait_gate,args=('paused','manual pause'))
    thread.start()
    try:
        assert entered.wait(1)
        assert thread.is_alive()
        coordinator.resume()
        thread.join(1)
        assert not thread.is_alive()
    finally:
        coordinator.resume()
        thread.join(1)


def test_failed_ni_close_does_not_claim_closed_and_can_be_retried():
    library=FakeNI()
    library.niUSRP_CloseSession.function=lambda session:-42
    radio=NIRadio('rx','192.168.10.8',library=library)
    with pytest.raises(RadioError):radio.close()
    assert radio.closed is False
    assert radio.session.value==7
    library.niUSRP_CloseSession.function=lambda session:0
    radio.close()
    assert radio.closed is True
    assert radio.session.value==0


def test_unconfirmed_device_close_blocks_new_attempt():
    radios=[]
    class FailingClose(SimulationRadio):
        allow_close=False
        def close(self):
            if not self.allow_close:raise RadioError('device close failed')
            super().close()
    def factory(*args,**kwargs):
        radio=FailingClose(*args[1:],**kwargs)
        radios.append(radio)
        return radio
    worker=TxWorker(factory=factory,speed=100)
    task=one_task().tasks()[0]
    first={'task':task,'attempt_id':'failed-close-attempt','seed':1}
    identity={'attempt_id':first['attempt_id'],'task_hash':task['task_hash']}
    try:
        worker.prepare(first)
        worker.start(identity)
        try:worker.stop(identity)
        except RadioError:pass
        with pytest.raises(RuntimeError,match='关闭'):
            worker.prepare({**first,'attempt_id':'next-close-attempt'})
        assert len(radios)==1
    finally:
        for radio in radios:radio.allow_close=True
        worker.close()


def test_watchdog_cannot_overwrite_the_next_prepared_task():
    boundary=threading.Event()
    release=threading.Event()
    finished=threading.Event()
    errors=[]
    class InterleavedWorker(TxWorker):
        def stop(self,*args,**kwargs):
            result=super().stop(*args,**kwargs)
            if threading.current_thread() is self.watchdog:
                boundary.set()
                release.wait(2)
            return result
    worker=InterleavedWorker(speed=100,lease_seconds=.15)
    task=one_task().tasks()[0]
    first={'task':task,'attempt_id':'watchdog-old-attempt','seed':1}
    next_body={**first,'attempt_id':'watchdog-new-attempt'}
    prepare_thread=None
    try:
        worker.prepare(first)
        assert boundary.wait(2)
        def prepare_next():
            try:worker.prepare(next_body)
            except Exception as exc:errors.append(exc)
            finally:finished.set()
        prepare_thread=threading.Thread(target=prepare_next)
        prepare_thread.start()
        assert not finished.wait(.08),'A new task entered before the watchdog completed its previous stop'
        release.set()
        prepare_thread.join(1)
        assert finished.is_set() and not errors
        status=worker.status()
        assert status['attempt_id']==next_body['attempt_id'] and status['state']=='prepared'
    finally:
        release.set()
        if prepare_thread:prepare_thread.join(1)
        worker.close()
