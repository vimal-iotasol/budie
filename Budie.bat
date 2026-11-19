@echo off
REM ============================================================
REM   Budie — Double-Click Application Launcher
REM ============================================================
cd /d "%~dp0"
if exist "Budie.vbs" (
    start "" "wscript.exe" "%~dp0Budie.vbs"
) else (
    call "%~dp0run.bat"
)
exit /b 0
