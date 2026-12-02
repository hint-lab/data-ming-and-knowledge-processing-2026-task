@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" call "%~dp0setup.bat" auto
if errorlevel 1 goto failed
".venv\Scripts\python.exe" tools\configure_gui.py --deepseek
if errorlevel 1 goto failed
echo DeepSeek chat, text and vision configuration saved. Restart run.bat to apply.
pause
exit /b 0
:failed
echo Configuration was not completed. Your existing .env was preserved.
pause
exit /b 1
