"""Stage and archive only application files, excluding captures and local keys."""
from hashlib import sha256
import argparse
import json
from pathlib import Path
import shutil
import sys
import zipfile

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from usrp_studio import __version__
parser=argparse.ArgumentParser()
parser.add_argument('--stage-only',action='store_true')
options=parser.parse_args()
source=root/'dist'/'USRPStudio'
destination=root/'release'/f'USRPStudio-{__version__}'
allowed_roots={'_internal','assets','licenses','plans'}
allowed_files={'USRPStudio.exe','README.txt','VERIFICATION.json','UI_DESIGN_REFERENCES.txt'}
staged=[]
for path in sorted(source.rglob('*')):
    if not path.is_file():continue
    relative=path.relative_to(source)
    if relative.parts[0] not in allowed_roots and str(relative) not in allowed_files:continue
    target=destination/relative
    target.parent.mkdir(parents=True,exist_ok=True)
    # Leave an identical running EXE in place when refreshing documentation.
    if not target.is_file() or sha256(target.read_bytes()).digest()!=sha256(path.read_bytes()).digest():
        shutil.copy2(path,target)
    fingerprint=sha256(target.read_bytes()).hexdigest()
    if fingerprint!=sha256(path.read_bytes()).hexdigest():raise RuntimeError('Release copy failed verification')
    staged.append((target,relative,{'path':relative.as_posix(),'bytes':target.stat().st_size,'sha256':fingerprint}))
if not (destination/'USRPStudio.exe').is_file():raise RuntimeError('Missing release executable')
manifest=destination/'manifest.json'
manifest.write_text(json.dumps({'application':'USRP Studio','version':__version__,
    'files':[entry for _,_,entry in staged]},ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
if options.stage_only:
    print(json.dumps({'folder':str(destination),'files':len(staged)+1},indent=2))
    raise SystemExit(0)
verification=json.loads((source/'VERIFICATION.json').read_text(encoding='utf-8'))
if verification['version']!=__version__ or verification['binary_sha256']!=sha256((source/'USRPStudio.exe').read_bytes()).hexdigest():
    raise RuntimeError('Verification does not match this release')
archive=root/'release'/f'USRPStudio-{__version__}-win64.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as bundle:
    for path,relative,_ in staged:bundle.write(path,'USRPStudio/'+relative.as_posix())
    bundle.write(manifest,'USRPStudio/manifest.json')
with zipfile.ZipFile(archive) as bundle:
    if bundle.testzip() is not None:raise RuntimeError('ZIP integrity failed')
    assert all('demo_captures' not in name and 'connection_profile' not in name for name in bundle.namelist())
print(json.dumps({'folder':str(destination),'archive':str(archive),'files':len(staged)+1,
    'archive_bytes':archive.stat().st_size,'archive_sha256':sha256(archive.read_bytes()).hexdigest()},indent=2))
