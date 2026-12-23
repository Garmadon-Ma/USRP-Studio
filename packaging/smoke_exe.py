"""Exercise the actual portable binary in an isolated child process."""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import time

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--mode',choices=['help','startup','demo','capture'],default='startup')
parser.add_argument('--receipt',type=Path,help='Successful actual capture receipt for capture preview')
parser.add_argument('--native',action='store_true',help='Exercise the native Windows platform instead of offscreen')
parser.add_argument('--exe',type=Path,help='Explicit portable executable for relocation verification')
args=parser.parse_args()
exe=args.exe.resolve() if args.exe else root/'dist'/'USRPStudio'/'USRPStudio.exe'
output=root/'previews'
output.mkdir(exist_ok=True)
suffix='_native' if args.native else ''
screenshot=output/('portable_'+args.mode+suffix+'.png')
command=[str(exe)]
if args.mode=='help':command+=['--help']
else:
    if args.mode=='demo':command+=['--demo']
    if args.mode=='capture':
        if not args.receipt:parser.error('--mode capture requires --receipt')
        command+=['--preview-receipt',str(args.receipt.resolve())]
    command+=['--screenshot',str(screenshot),'--quit-after','60000' if args.mode=='demo' else '2500']
environment={k:v for k,v in os.environ.items() if not k.startswith(('PYTHON','CONDA','QT_','QML'))}
environment['PATH']=os.pathsep.join([str(exe.parent),str(Path(os.environ.get('WINDIR',r'C:\Windows'))/'System32'),os.environ.get('WINDIR',r'C:\Windows')])
environment.update(QT_QPA_PLATFORM='offscreen',USRP_STUDIO_TRACE='1')
if args.native:environment.pop('QT_QPA_PLATFORM',None)
started_epoch=time.time()
started=time.monotonic()
child=subprocess.Popen(command,cwd=exe.parent,env=environment,stdout=subprocess.PIPE,
    stderr=subprocess.PIPE,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
timed_out=False
try:
    stdout,stderr=child.communicate(timeout=75 if args.mode=='demo' else 18)
except subprocess.TimeoutExpired:
    timed_out=True
    child.kill()
    stdout,stderr=child.communicate()
report={'mode':args.mode,'native':args.native,'executable':str(exe),
    'binary_sha256':sha256(exe.read_bytes()).hexdigest(),
    'exit_code':child.returncode,'timed_out':timed_out,
    'elapsed_seconds':round(time.monotonic()-started,3),
    'stdout':stdout.decode('utf-8',errors='replace'),'stderr':stderr.decode('utf-8',errors='replace'),
    'screenshot_created':screenshot.is_file() and screenshot.stat().st_mtime>=started_epoch}
if args.mode=='capture':
    receipt=json.loads(args.receipt.read_text(encoding='utf-8'))
    report['capture_receipt']=str(args.receipt.resolve())
    report['capture_modulation']=receipt['task']['modulation']
    report['capture_simulated']=receipt['metadata']['simulated']
for name in ['boot_trace.log','startup_error.log']:
    path=exe.parent/name
    if path.is_file():report[name]=path.read_text(encoding='utf-8',errors='replace')
if args.mode=='demo':
    receipts=[]
    for path in (exe.parent/'demo_captures').rglob('receipt.json'):
        value=json.loads(path.read_text(encoding='utf-8'))
        receipts.append({'path':str(path),'status':value['status'],
                         'modulation':value['task']['modulation'],'rate':value['task']['rate']})
    report['receipts']=receipts
report['passed']=child.returncode==0 and not timed_out and (args.mode=='help' or report['screenshot_created'])
if args.mode=='demo':
    report['passed']=report['passed'] and len(receipts)==18 and all(r['status']=='success' for r in receipts)
(root/('verification_exe_'+args.mode+suffix+'.json')).write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False,indent=2))
raise SystemExit(0 if report['passed'] else 1)
