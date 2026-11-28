@echo off
setlocal DisableDelayedExpansion
"%SystemRoot%\System32\chcp.com" 65001 >nul
set "voicePython=%~dp0runtime\python.exe"
if not exist "%voicePython%" set "voicePython=%~dp0venv\Scripts\python.exe"
if not exist "%voicePython%" (
    echo 找不到工作流的 Python。請完整解壓 Windows 工作流發行包後，再開啟這個檔案。
    pause
    exit /b 1
)
"%voicePython%" -B -X utf8 "%~dp0workflow\workflow.py" menu
set "voiceExit=%errorlevel%"
if not "%voiceExit%"=="0" pause
exit /b %voiceExit%
