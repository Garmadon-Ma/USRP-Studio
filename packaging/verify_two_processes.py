"""Run the packaged TX worker and a separate coordinator over loopback HTTP."""
from hashlib import sha256
import json
import os
from pathlib import Path
import secrets
import socket
import subprocess
import sys
import time
import uuid

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from usrp_studio.coordinator import Coordinator
from usrp_studio import __version__
from usrp_studio.network import WorkerClient
from usrp_studio.plan import Plan

exe=root/'release'/f'USRPStudio-{__version__}'/'USRPStudio.exe'
temporary=root.parent/'tmp'/('studio-process-verification-'+uuid.uuid4().hex[:8])
temporary.mkdir(parents=True)
with socket.socket() as reservation:
    reservation.bind(('127.0.0.1',0))
    port=reservation.getsockname()[1]
token=secrets.token_urlsafe(24)
profile={'backend':'simulation','tx_device':'sim-tx-process','tx_antenna':'TX1',
         'listen_host':'127.0.0.1','listen_port':port,'token':token}
profile_path=temporary/'worker_profile.json'
profile_path.write_text(json.dumps(profile),encoding='utf-8')
environment={k:v for k,v in os.environ.items() if not k.startswith(('PYTHON','CONDA','QT_','QML'))}
environment['PATH']=os.pathsep.join([str(exe.parent),str(Path(os.environ.get('WINDIR',r'C:\Windows'))/'System32'),os.environ.get('WINDIR',r'C:\Windows')])
child=subprocess.Popen([str(exe),'--agent','--profile',str(profile_path)],cwd=exe.parent,
                       env=environment,creationflags=subprocess.CREATE_NO_WINDOW)
report={'binary_sha256':sha256(exe.read_bytes()).hexdigest(),'backend':'simulation',
        'separate_processes':child.pid!=os.getpid(),'hardware_validated':False}
events=[]
try:
    client=WorkerClient('127.0.0.1',port,token,timeout=2)
    deadline=time.monotonic()+12
    while True:
        try:
            health=client.call('/health')
            break
        except (OSError,ValueError,RuntimeError):
            if child.poll() is not None or time.monotonic()>deadline:raise RuntimeError('Packaged worker did not become ready')
            time.sleep(.1)
    plan=Plan(name='Independent-process verification',modulations=['QPSK','64QAM'],distances=[1],repetitions=1,duration=.05)
    coordinator=Coordinator(plan,client,{'backend':'simulation','rx_device':'sim-rx-process',
        'rx_antenna':'RX2','settle_seconds':.01,'output_dir':str(temporary/'captures'),
        'auto_confirm_simulation':True,'save_hardware':True,'simulation_speed':10},events.append)
    coordinator.run()
    completions=[e for e in events if e['kind']=='completed']
    report.update(state=coordinator.state,completed_tasks=len(completions),worker_final_state=client.call('/status')['state'])
    report['passed']=coordinator.state=='completed' and len(completions)==6 and report['worker_final_state']=='stopped'
    assert report['passed'],events[-2:]
    # Exercise an unexpected stop through the public API of the actual EXE.
    fault_plan=Plan(name='Packaged unexpected-stop verification',rates=[400000],
        modulations=['QPSK'],distances=[1],repetitions=1,duration=.1)
    fault_events=[]
    interrupted=False
    def interrupt_capture(event):
        global interrupted
        fault_events.append(event)
        if event['kind']=='progress' and not interrupted:
            interrupted=True
            status=client.call('/status')
            client.call('/stop',{'attempt_id':status['attempt_id'],'task_hash':status['task_hash']})
    fault=Coordinator(fault_plan,client,{'backend':'simulation','rx_device':'sim-rx-process',
        'rx_antenna':'RX2','settle_seconds':.01,'output_dir':str(temporary/'fault_captures'),
        'auto_confirm_simulation':True,'save_hardware':True,'simulation_speed':10},interrupt_capture)
    fault.run()
    fault_successes=sum(e['kind']=='completed' for e in fault_events)
    assert interrupted and fault.state=='failed' and fault_successes==0
    report['unexpected_stop']={'state':fault.state,'successful_captures':fault_successes,'passed':True}

    # Read-only status polling must not extend the transmitter heartbeat lease.
    watchdog_task=fault_plan.tasks()[0]
    watchdog_attempt='watchdog-'+uuid.uuid4().hex
    identity={'attempt_id':watchdog_attempt,'task_hash':watchdog_task['task_hash']}
    client.call('/prepare',{'task':watchdog_task,'attempt_id':watchdog_attempt,'seed':1})
    client.call('/start',identity)
    deadline=time.monotonic()+14
    while True:
        status=client.call('/status')
        if status['state']=='failed':break
        if time.monotonic()>deadline:raise RuntimeError('Packaged watchdog did not stop transmission')
        time.sleep(.1)
    assert status.get('stop_confirmed') is True and '心跳' in status.get('error','')
    report['watchdog']={'state':status['state'],'stop_confirmed':status['stop_confirmed'],'passed':True}
except Exception as exc:
    report.update(passed=False,error=str(exc))
finally:
    if child.poll() is None:
        child.terminate()
        try:child.wait(timeout=5)
        except subprocess.TimeoutExpired:child.kill();child.wait()
    (root/'verification_two_processes.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
raise SystemExit(0 if report['passed'] else 1)
