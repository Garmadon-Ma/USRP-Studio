"""Copy installed dependency license/notice files into the portable build."""
from importlib.metadata import distribution
from pathlib import Path
import shutil

root=Path(__file__).resolve().parents[1]
output=root/'dist'/'USRPStudio'/'licenses'
output.mkdir(parents=True,exist_ok=True)
packages=['numpy','scipy','PySide6-Essentials','PySide6-Addons','shiboken6','pyqtgraph','pyqtdarktheme','darkdetect','threadpoolctl','PyInstaller']
summary=[]
for package in packages:
    dist=distribution(package)
    count=0
    for entry in dist.files or []:
        lowered=str(entry).lower()
        if not any(word in lowered for word in ('license','copying','notice')):
            continue
        if '..' in entry.parts:
            continue
        source=Path(dist.locate_file(entry))
        if not source.is_file() or source.suffix.lower() in ('.py','.pyc','.pyd','.dll'):
            continue
        target=output/package/Path(*entry.parts)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(source,target)
        count+=1
    summary.append(f'{package} {dist.version}: {count} license/notice files')
(output/'DEPENDENCIES.txt').write_text('\n'.join(summary)+'\n\n'
    'Dependency versions are pinned in the source requirements.txt.\n'
    'Qt/PySide: https://www.qt.io/qt-for-python\n'
    'NumPy: https://numpy.org/\nSciPy: https://scipy.org/\n'
    'pyqtgraph: https://www.pyqtgraph.org/\nPyInstaller: https://pyinstaller.org/\n'
    'Microsoft runtime DLLs are supplied by the installed official PySide6 wheel.\n'
    'NI driver binaries and Windows font files are not redistributed.\n',encoding='utf-8')
print('\n'.join(summary))
