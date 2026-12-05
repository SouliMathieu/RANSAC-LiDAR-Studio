@echo off
setlocal
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
 echo Executez install.bat en premier.
 pause
 exit /b 1
)
set PYTHONUTF8=1
".venv\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1
pause
