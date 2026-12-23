@echo off
cd /d "%~dp0"
if exist "..\.venv-studio\Scripts\pythonw.exe" (
  start "" "..\.venv-studio\Scripts\pythonw.exe" "%~dp0app.py" --demo
) else (
  python app.py --demo
)
