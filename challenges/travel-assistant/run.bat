@echo off
setlocal EnableExtensions
cd /d "%~dp0"
chcp 65001 >nul
set "PYTHONUTF8=1"
if not exist ".venv\Scripts\python.exe" call "%~dp0setup.bat" auto
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -c "import fastapi,uvicorn,sqlmodel,httpx,dotenv,chromadb,PIL" >nul 2>nul
if errorlevel 1 call "%~dp0setup.bat" auto
if errorlevel 1 goto failed
if not exist ".env" (
    ".venv\Scripts\python.exe" tools\configure_gui.py
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" tools\bootstrap.py
if errorlevel 1 goto failed
exit /b 0
:failed
echo Please check the error above. See README.txt for setup instructions.
pause
exit /b 1