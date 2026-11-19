@echo off
REM ============================================================
REM  Budie — Double-click launcher (run from source)
REM  Usage: double-click run.bat
REM  - Auto-detects Python (local .venv first, then system python)
REM  - Installs dependencies on first run if missing
REM  - Launches the overlay WITHOUT a console window (pythonw)
REM ============================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "PYTHON="
set "PYTHONW="

REM 1) Prefer the project virtual environment
if exist ".venv\Scripts\python.exe" (
    set "PYTHON=%~dp0.venv\Scripts\python.exe"
    set "PYTHONW=%~dp0.venv\Scripts\pythonw.exe"
) else (
    REM 2) Fall back to system Python
    where python >nul 2>&1
    if !errorlevel! equ 0 (
        for /f "delims=" %%i in ('where python') do (
            set "PYTHON=%%i"
            set "PYTHONW=%%~dpipythonw.exe"
            goto :python_found
        )
    )
)
:python_found

if not defined PYTHON (
    echo.
    echo [Budie] ERROR: Python not found.
    echo Please install Python 3.10+ from https://www.python.org/downloads/
    echo and make sure "Add Python to PATH" is checked during installation.
    echo.
    pause
    exit /b 1
)

echo [Budie] Using Python: %PYTHON%

REM 3) Check whether dependencies are installed; install if missing
"%PYTHON%" -c "import PyQt6" >nul 2>&1
if errorlevel 1 (
    echo [Budie] First run — installing dependencies...
    "%PYTHON%" -m pip install --upgrade pip
    "%PYTHON%" -m pip install -r "%~dp0requirements.txt"
    if errorlevel 1 (
        echo.
        echo [Budie] ERROR: Failed to install dependencies.
        pause
        exit /b 1
    )
)

REM 4) Launch the app with pythonw.exe (no console window)
echo [Budie] Launching overlay...
if defined PYTHONW if exist "%PYTHONW%" (
    start "" "%PYTHONW%" "%~dp0src\main.py"
) else (
    REM Fallback: use python.exe (a console window will briefly appear)
    start "" "%PYTHON%" "%~dp0src\main.py"
)

exit /b 0
