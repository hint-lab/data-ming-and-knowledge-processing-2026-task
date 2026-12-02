@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" call "%~dp0setup.bat" auto
if errorlevel 1 goto failed
".venv\Scripts\python.exe" tools\configure_gui.py
if errorlevel 1 goto failed
echo Configuration saved. Restart run.bat to apply.
pause
exit /b 0
:failed
pause
exit /b 1