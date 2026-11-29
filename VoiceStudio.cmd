@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" (
  echo Missing .venv Python. Please install the project environment first.
  pause
  exit /b 1
)
start "Voice Studio" ".venv\Scripts\pythonw.exe" "%~dp0voice_studio.py"
