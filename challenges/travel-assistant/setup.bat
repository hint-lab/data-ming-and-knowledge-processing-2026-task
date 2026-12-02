@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYLAUNCH="
for %%V in (3.11 3.12 3.13 3.10) do if not defined PYLAUNCH (
  py -%%V -c "import sys" >nul 2>nul
  if not errorlevel 1 set "PYLAUNCH=py -%%V"
)
if not defined PYLAUNCH (
  python -c "import sys; assert (3,10) <= sys.version_info[:2] < (3,14)" >nul 2>nul
  if not errorlevel 1 set "PYLAUNCH=python"
)
if not defined PYLAUNCH (
  echo Install Python 3.11 from https://www.python.org/downloads/
  echo Tick Add Python to PATH, then run run.bat again.
  if /i not "%~1"=="auto" pause
  exit /b 1
)
%PYLAUNCH% tools\bootstrap.py --setup
if errorlevel 1 exit /b 1
echo Environment ready. Run run.bat; first launch asks for all API settings.
if /i not "%~1"=="auto" pause
exit /b 0