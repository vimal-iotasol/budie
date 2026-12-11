@echo off
REM ============================================================
REM  Build Budie as a standalone Windows executable (no Python
REM  required on the end user's machine).
REM  Output: dist\Budie\Budie.exe
REM ============================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"

set "PYTHON="
if exist ".venv\Scripts\python.exe" (
    set "PYTHON=%~dp0.venv\Scripts\python.exe"
) else (
    where python >nul 2>&1
    if !errorlevel! equ 0 (
        for /f "delims=" %%i in ('where python') do (
            set "PYTHON=%%i"
            goto :found
        )
    )
)
:found

if not defined PYTHON (
    echo [Budie] ERROR: Python 3.10+ not found. Install Python first or run setup_budie.py.
    pause
    exit /b 1
)

echo [Budie] Using Python: %PYTHON%
"%PYTHON%" -m PyInstaller --version >nul 2>&1
if errorlevel 1 (
    echo [Budie] Installing PyInstaller...
    "%PYTHON%" -m pip install pyinstaller
)

echo [Budie] Building standalone executable with PyInstaller...
"%PYTHON%" -m PyInstaller "%~dp0budie.spec" --clean --noconfirm

if errorlevel 1 (
    echo.
    echo [Budie] ERROR: Build failed.
    pause
    exit /b 1
)

REM Copy user-editable config, .env template, and context next to Budie.exe so the app reads them.
echo [Budie] Copying config.json, .env.example, and context\ next to executable...
copy /Y "%~dp0config.json" "%~dp0dist\Budie\config.json" >nul
if exist "%~dp0.env.example" (
    copy /Y "%~dp0.env.example" "%~dp0dist\Budie\.env.example" >nul
    if not exist "%~dp0dist\Budie\.env" (
        copy /Y "%~dp0.env.example" "%~dp0dist\Budie\.env" >nul
    )
)
if not exist "%~dp0dist\Budie\context" mkdir "%~dp0dist\Budie\context"
if exist "%~dp0context\resume.txt" copy /Y "%~dp0context\resume.txt" "%~dp0dist\Budie\context\resume.txt" >nul
if exist "%~dp0context\job_description.txt" copy /Y "%~dp0context\job_description.txt" "%~dp0dist\Budie\context\job_description.txt" >nul
if exist "%~dp0context\profiles.json" copy /Y "%~dp0context\profiles.json" "%~dp0dist\Budie\context\profiles.json" >nul

REM Create data\ directory and copy prebuilt knowledge base index if present
REM (explicitly excluding personal conversation_history.sqlite3).
if not exist "%~dp0dist\Budie\data" mkdir "%~dp0dist\Budie\data"
if exist "%~dp0data\servicenow_docs.sqlite3" (
    copy /Y "%~dp0data\servicenow_docs.sqlite3" "%~dp0dist\Budie\data\servicenow_docs.sqlite3" >nul 2>&1
    echo [Budie] Copied prebuilt local knowledge base index.
) else if exist "%~dp0data\docs.sqlite3" (
    copy /Y "%~dp0data\docs.sqlite3" "%~dp0dist\Budie\data\docs.sqlite3" >nul 2>&1
    echo [Budie] Copied prebuilt local knowledge base index.
)

echo.
echo [Budie] Build complete! Executable located at:
echo         %~dp0dist\Budie\Budie.exe
echo.
echo [Note] For crisp OCR word spacing on browser quiz assessments, install Tesseract-OCR
echo        on the target PC (winget install -e --id UB-Mannheim.TesseractOCR). RapidOCR works as fallback.
echo You can zip the entire "dist\Budie" folder and distribute it.
pause
exit /b 0
