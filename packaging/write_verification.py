from datetime import datetime,timezone
from hashlib import sha256
from importlib.metadata import version
import json
import sys
from pathlib import Path
import xml.etree.ElementTree as ET

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from usrp_studio import PROTOCOL_VERSION,__version__
exe=root/'release'/f'USRPStudio-{__version__}'/'USRPStudio.exe'
binary=sha256(exe.read_bytes()).hexdigest()
reports={name:json.loads((root/filename).read_text(encoding='utf-8')) for name,filename in {
    'native_portable_startup':'verification_exe_startup_native.json',
    'real_capture_gui_preview':'verification_exe_capture_native.json',
    'packaged_18_task_simulation':'verification_exe_demo.json',
    'independent_processes':'verification_two_processes.json'}.items()}
for name,report in reports.items():
    if not report['passed'] or report['binary_sha256']!=binary:
        raise RuntimeError(f'Acceptance evidence does not match final binary: {name}')
tests={}
for name,filename in [('source_suite','verification-tests.xml')]:
    suite=ET.parse(root/filename).getroot().find('testsuite')
    tests[name]={key:int(suite.attrib.get(key,0)) for key in ('tests','failures','errors','skipped')}
    assert tests[name]['failures']==tests[name]['errors']==0
assert tests['source_suite']['tests']==103
headers=root.parent/'tmp'/'ni-driver-inspect'/'headers'
hardware_path=root/'verification_hardware.json'
hardware=json.loads(hardware_path.read_text(encoding='utf-8')) if hardware_path.is_file() else None
previous_hardware=None
if hardware:
    assert hardware['passed']
    if hardware['binary_sha256']!=binary:
        previous_hardware,hardware=hardware,None
constellation_path=root/'verification_constellation.json'
constellation_test=json.loads(constellation_path.read_text(encoding='utf-8')) if constellation_path.is_file() else None
previous_constellation=None
if constellation_test:
    assert constellation_test['passed']
    if constellation_test['binary_sha256']!=binary:
        previous_constellation,constellation_test=constellation_test,None
report={
    'application':'USRP Studio','version':__version__,'protocol_version':PROTOCOL_VERSION,'verified_utc':datetime.now(timezone.utc).isoformat(),
    'acceptance':'software_and_400k_short_hardware_sweep_verified_full_acceptance_pending' if hardware else 'software_verified_real_hardware_acceptance_pending',
    'binary_sha256':binary,'tests':tests,
    'portable_exe':{name:{k:v for k,v in report.items() if k not in ('boot_trace.log','stdout','stderr','receipts')} for name,report in reports.items()},
    'packaged_simulation_successful_captures':len(reports['packaged_18_task_simulation']['receipts']),
    'dependencies':{name:version(name) for name in ('numpy','scipy','PySide6-Essentials','PySide6-Addons','pyqtgraph','pyqtdarktheme','darkdetect')},
    'ni_api_evidence':{'source':'User-provided NI-USRP 25.3.1 offline installer',
        'headers_sha256':{name:sha256((headers/name).read_bytes()).hexdigest() for name in ('EXTC_USRPH.NIUSRP32I.MAIN','EXTC_USRPTYPH.NIUSRP32I.MAIN')},
        'required_dll_exports_inspected':True,'abi_simulation_tested':True,'real_driver_device_streaming_tested':bool(hardware)},
    'real_hardware_short_test':hardware,
    'previous_release_real_hardware_test':previous_hardware,
    'real_capture_constellation_test':constellation_test,
    'previous_release_constellation_test':previous_constellation,
    'not_yet_verified':['Full 360-task real hardware collection and 20-second continuity',
        '20k resampling and 1M mode on actual radios','BER/EVM and on-site gain calibration','Actual two-PC LAN operation',
        'Real network disconnect transmitter stop','On-site gain and antenna calibration',
        'Legacy Modulation Toolkit waveform bit-equivalence'],
    'requirements_evidence':{
        'single_pc_dual_usrp':'Normal GUI start automatically creates loopback-only TX worker; 18-format/rate sweep, stop cleanup, launch failure, distinct-device guard and legacy profile migration covered in simulation',
        'standard_plan':'360 tasks, six formats, three target rates, two distances, ten repetitions, twenty seconds',
        'workflow_synchronization':'Task/attempt identity on acknowledgements and heartbeat, final live-transmitter confirmation, verified device close before success receipt',
        'fault_handling':'Unexpected transmitter stop and mismatched acknowledgements invalidate capture; watchdog lifecycle serialized; failed close blocks new tasks; simulation manual pause remains manual',
        '20k_path':'20k baseband / 200k hardware, streaming tenfold interpolation and decimation',
        'pn13_to_pn20':'Bounded-memory LFSR and filter state across blocks',
        'resume':'Successful receipts, matching context, file hashes and expected sample counts required',
        'data_tools':'Legacy paired CSV import and normalized NPY segmentation checked against provided samples',
        'desktop':'Four Qt pages rendered; native portable startup and complete EXE simulation passed',
        'constellation_recovery':'Independent-message tests cover six formats at three sample rates with fractional delay, sample-clock mismatch, carrier offset and noise; noise, tones and mismatched modulation cannot claim lock; raw IQ and spectrum unchanged',
        'ui_choice_semantics':'Single mode has one modulation dropdown and an editable numeric IQ rate. Scan mode has modulation checkboxes and entered rate lists. Distance/TX gain/RX gain share editable rows; duplicate distances/rates are rejected and plans round-trip. Receiver preview uses the same entered plan settings.',
        'expanded_parameters':'32PSK, 64PSK and 256QAM waveform peak and chunk-continuity checks; new custom rates and added formats tested through capture, file lengths and resume. Clock divisor rules plus existing tenfold conversion apply, with exact rate readback still required from NI.',
        'ui_foundation':'PyQtDarkTheme dark theme (MIT), charcoal surfaces, soft corners and subtle purple accents based on the user-supplied screenshot; dependency notices and references included',
        'plot_interaction':'All three plots automatically fit current samples on both axes. Wheel events over plot and axes leave ranges unchanged; changing rate and amplitude expands and shrinks ranges. Spectrum fill follows current data minimum.',
        'deployment':'Release tested after relocation with external Python/Conda paths removed'}
}
payload=json.dumps(report,ensure_ascii=False,indent=2)+'\n'
(root/'VERIFICATION.json').write_text(payload,encoding='utf-8')
(root/'dist'/'USRPStudio'/'VERIFICATION.json').write_text(payload,encoding='utf-8')
print(json.dumps({'acceptance':report['acceptance'],'source_tests':tests,'successful_exe_captures':report['packaged_simulation_successful_captures'],'binary_sha256':binary},indent=2))
