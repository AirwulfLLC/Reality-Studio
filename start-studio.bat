@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
set PY=runtime\python\python.exe
if not exist "%PY%" set PY=.venv\Scripts\python.exe
"%PY%" -m aertak.studio %*
if errorlevel 1 pause
