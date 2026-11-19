@echo off
REM ============================================================
REM  Build Budie as a standalone Windows executable (no Python
REM  required on the end user's machine).
REM  Output: dist\Budie\Budie.exe
REM ============================================================
setlocal
cd /d "%~dp0"

set "PYTHON="
if exist ".venv\Scripts\python.exe" (
    set "PYTHON=%~dp0.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if !errorlevel! equ 0 (
        for /f "delims=" %%i in ('where python') do set "PYTHON=%%i" & goto :found
    )
)
:found

if not defined PYTHON (
    echo [Budie] ERROR: Python not found. Install Python 3.10+ first.
    pause
    exit /b 1
)

echo [Budie] Building standalone executable with PyInstaller...
"%PYTHON%" -m pip install pyinstaller >nul 2>&1
"%PYTHON%" -m PyInstaller "%~dp0budie.spec" --clean --noconfirm

if errorlevel 1 (
    echo.
    echo [Budie] ERROR: Build failed.
    pause
    exit /b 1
)

REM Copy user-editable config + context next to Budie.exe so the app reads them.
echo [Budie] Copying config.json and context\ next to executable...
copy /Y "%~dp0config.json" "%~dp0dist\Budie\config.json" >nul
if not exist "%~dp0dist\Budie\context" mkdir "%~dp0dist\Budie\context"
copy /Y "%~dp0context\resume.txt" "%~dp0dist\Budie\context\resume.txt" >nul
copy /Y "%~dp0context\job_description.txt" "%~dp0dist\Budie\context\job_description.txt" >nul

REM Include a prebuilt local documentation index when one exists.
if exist "%~dp0data\servicenow_docs.sqlite3" (
    if not exist "%~dp0dist\Budie\data" mkdir "%~dp0dist\Budie\data"
    copy /Y "%~dp0data\servicenow_docs.sqlite3" "%~dp0dist\Budie\data\servicenow_docs.sqlite3" >nul
    echo [Budie] Copied local ServiceNow documentation index.
)

echo.
echo [Budie] Build complete! Executable located at:
echo         %~dp0dist\Budie\Budie.exe
echo.
echo You can zip the entire "dist\Budie" folder and distribute it.
pause
exit /b 0
