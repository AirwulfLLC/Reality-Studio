@echo off
set PYTHONPATH=%~dp0src
set PY=%~dp0runtime\python\python.exe
if not exist "%PY%" set PY=%~dp0.venv\Scripts\python.exe
"%PY%" -m aertak.cli %*
