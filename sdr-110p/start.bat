@echo off
rem Downloads a private copy of Python if needed, then starts SDR-110p.
setlocal
cd /d "%~dp0"
set "UV_INSTALL_DIR=%CD%\.uv"
set "UV_NO_MODIFY_PATH=1"
set "UV_PYTHON_INSTALL_DIR=%CD%\.python"
set "UV=.uv\uv.exe"
if not exist "%UV%" (
    echo Downloading the uv installer tool ...
    powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
if not exist "%UV%" set "UV=.uv\bin\uv.exe"
if not exist "%UV%" goto fail

".venv\Scripts\python.exe" -c "import sys, pip; sys.exit(not (3,11)<=sys.version_info[:2]<=(3,13))" >nul 2>&1
if not errorlevel 1 goto run
echo Downloading Python 3.12 ...
"%UV%" venv --clear --seed --managed-python --python 3.12 .venv
if errorlevel 1 goto fail

:run
".venv\Scripts\python.exe" run.py %*
if errorlevel 1 goto fail
exit /b 0

:fail
echo.
echo Something went wrong. Copy the messages above and send them for help.
pause
exit /b 1
