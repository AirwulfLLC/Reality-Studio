@echo off
cd /d "%~dp0"
set PYTHONPATH=%~dp0src
set PYW=runtime\python\pythonw.exe
if not exist "%PYW%" set PYW=.venv\Scripts\pythonw.exe
if not exist "%PYW%" (
    echo Aertak is not installed in this folder: run install.bat.
    pause
    exit /b 1
)
start "" "%PYW%" -m aertak.start
