@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    py -3.12 -m venv .venv
    if errorlevel 1 goto error
)
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto error
".venv\Scripts\python.exe" -m pip check
if errorlevel 1 goto error
echo Installation OK. Lancez start.bat.
pause
exit /b 0
:error
echo Installation interrompue. Verifiez Python 3.12 et la connexion Internet.
pause
exit /b 1
