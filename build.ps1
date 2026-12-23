param([switch]$Console)
$ErrorActionPreference = 'Stop'
$studioRoot = $PSScriptRoot
$studioPython = Join-Path (Split-Path $studioRoot -Parent) '.venv-studio\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $studioPython)) { throw 'Project Python environment is missing.' }
Set-Location -LiteralPath $studioRoot
$studioBuildArgs = @('-m','PyInstaller','--noconfirm','--onedir','--name','USRPStudio','--add-data','assets;assets','--icon','assets\logo.ico')
if ($Console) { $studioBuildArgs += '--console' } else { $studioBuildArgs += '--windowed' }
$studioBuildArgs += @('--hidden-import','PySide6.QtOpenGL','--hidden-import','PySide6.QtOpenGLWidgets','--hidden-import','PySide6.QtSvg')
$studioBuildArgs += @('--collect-all','qdarktheme')
$studioExcluded = @('PyQt5','PyQt6','PySide2','matplotlib','pandas','tkinter','torch','tensorflow','IPython','notebook','pytest','_pytest','dask','distributed','sphinx','docutils','bokeh','h5py','numba','llvmlite','sympy','sklearn','statsmodels','pyarrow','xarray','botocore','boto3','jupyter','jupyter_client','jupyter_core','jupyterlab','PySide6.QtWebEngineCore','PySide6.QtWebEngineWidgets','PySide6.QtQml','PySide6.QtQuick','PySide6.QtPdf','PySide6.Qt3DCore')
foreach ($studioModule in $studioExcluded) { $studioBuildArgs += @('--exclude-module',$studioModule) }
$studioBuildArgs += 'app.py'
& $studioPython @studioBuildArgs
if ($LASTEXITCODE -ne 0) { throw 'PyInstaller build failed.' }
$studioInternal = Join-Path $studioRoot 'dist\USRPStudio\_internal'
$studioRuntimeSource = Join-Path (Split-Path (Split-Path $studioPython -Parent) -Parent) 'Lib\site-packages\PySide6'
foreach ($studioRuntimeName in @('msvcp140.dll','msvcp140_1.dll','msvcp140_2.dll','vcruntime140.dll','vcruntime140_1.dll','concrt140.dll')) {
    $studioRuntimeFile = Join-Path $studioRuntimeSource $studioRuntimeName
    if (Test-Path -LiteralPath $studioRuntimeFile) { Copy-Item -LiteralPath $studioRuntimeFile -Destination $studioInternal -Force }
}
Copy-Item -LiteralPath (Join-Path $studioRoot 'README.txt') -Destination (Join-Path $studioRoot 'dist\USRPStudio\README.txt') -Force
Copy-Item -LiteralPath (Join-Path $studioRoot 'UI_DESIGN_REFERENCES.txt') -Destination (Join-Path $studioRoot 'dist\USRPStudio\UI_DESIGN_REFERENCES.txt') -Force
$studioPlans = Join-Path $studioRoot 'dist\USRPStudio\plans'
New-Item -ItemType Directory -Path $studioPlans -Force | Out-Null
Copy-Item -LiteralPath (Join-Path $studioRoot 'plans\standard_plan.json') -Destination $studioPlans -Force
& $studioPython (Join-Path $studioRoot 'packaging\collect_licenses.py')
if ($LASTEXITCODE -ne 0) { throw 'Dependency notice collection failed.' }
Write-Output 'Portable application folder: dist\USRPStudio'
