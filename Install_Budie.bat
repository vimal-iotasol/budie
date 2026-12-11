@echo off
REM ============================================================
REM   Budie — One-Click Installer & Desktop Shortcut Creator
REM   Just double-click this file to install and set up Budie!
REM   NO TERMINAL OR COMMAND-LINE KNOWLEDGE REQUIRED.
REM ============================================================
setlocal EnableDelayedExpansion
title Budie - Easy Setup Installer
cd /d "%~dp0"

echo ============================================================
echo           Budie - Stealth AI Interview Copilot Setup
echo ============================================================
echo.

REM 1. Detect Python
set "PYTHON="
where python >nul 2>&1
if !errorlevel! equ 0 (
    for /f "delims=" %%i in ('where python') do (
        set "PYTHON=%%i"
        goto :python_detected
    )
)

REM Check default Windows Python installation directories
for /d %%D in ("%LOCALAPPDATA%\Programs\Python\Python3*") do (
    if exist "%%D\python.exe" (
        set "PYTHON=%%D\python.exe"
        goto :python_detected
    )
)
for /d %%D in ("%ProgramFiles%\Python3*") do (
    if exist "%%D\python.exe" (
        set "PYTHON=%%D\python.exe"
        goto :python_detected
    )
)
for /d %%D in ("C:\Python3*") do (
    if exist "%%D\python.exe" (
        set "PYTHON=%%D\python.exe"
        goto :python_detected
    )
)

:python_detected
if not defined PYTHON (
    echo [!] Python 3.10+ was not found on your system.
    echo Opening Python download page...
    start https://www.python.org/downloads/
    
    REM Show friendly Windows notification
    powershell -Command "[System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms'); [System.Windows.Forms.MessageBox]::Show('Python is required to run Budie.`n`nPlease download and install Python (check the box: Add Python to PATH).`nThen double-click Install_Budie.bat again.', 'Budie Setup - Python Needed', [System.Windows.Forms.MessageBoxButtons]::OK, [System.Windows.Forms.MessageBoxIcon]::Information)" >nul 2>&1
    pause
    exit /b 1
)

echo [*] Found Python: %PYTHON%
echo.

REM 2. Create isolated virtual environment if missing
if not exist ".venv\Scripts\python.exe" (
    echo [*] Creating isolated environment (.venv)...
    "%PYTHON%" -m venv "%~dp0.venv"
    if errorlevel 1 (
        echo [!] Failed to create virtual environment. Trying direct pip...
    )
)

set "VENV_PYTHON=%~dp0.venv\Scripts\python.exe"
set "VENV_PYTHONW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%VENV_PYTHON%" (
    set "VENV_PYTHON=%PYTHON%"
    set "VENV_PYTHONW=%PYTHON%"
)

REM 3. Run cross-platform compatibility scan & install dependencies + initial config
echo [*] Running Budie Compatibility & Dependency Installer...
"%PYTHON%" "%~dp0setup_budie.py" --install --with-tesseract
if errorlevel 1 (
    echo [!] Retrying pip install directly in .venv...
    "%VENV_PYTHON%" -m pip install --upgrade pip
    "%VENV_PYTHON%" -m pip install -r "%~dp0requirements.txt"
)

REM 4. Create Desktop & Start Menu Shortcuts using VBScript
echo [*] Creating Desktop Shortcut 'Budie'...
set "SHORTCUT_VBS=%TEMP%\CreateBudieShortcut_%RANDOM%.vbs"
(
    echo Set oWS = WScript.CreateObject^("WScript.Shell"^)
    echo sDesk = oWS.SpecialFolders^("Desktop"^)
    echo Set oLink = oWS.CreateShortcut^(sDesk ^& "\Budie.lnk"^)
    echo oLink.TargetPath = "%~dp0Budie.vbs"
    echo oLink.WorkingDirectory = "%~dp0"
    echo oLink.Description = "Budie - Stealth AI Interview Copilot"
    echo If oWS.Environment^("SYSTEM"^)^("OS"^) = "Windows_NT" Then
    echo     oLink.IconLocation = "%~dp0.venv\Scripts\pythonw.exe,0"
    echo End If
    echo oLink.Save
    echo.
    echo sPrograms = oWS.SpecialFolders^("Programs"^)
    echo Set oLink2 = oWS.CreateShortcut^(sPrograms ^& "\Budie.lnk"^)
    echo oLink2.TargetPath = "%~dp0Budie.vbs"
    echo oLink2.WorkingDirectory = "%~dp0"
    echo oLink2.Description = "Budie - Stealth AI Interview Copilot"
    echo oLink2.Save
) > "%SHORTCUT_VBS%"

cscript //nologo "%SHORTCUT_VBS%"
del /f /q "%SHORTCUT_VBS%" >nul 2>&1

echo.
echo ============================================================
echo   [SUCCESS] Budie has been installed successfully!
echo   A shortcut named 'Budie' is now on your Desktop.
echo   You can double-click it anytime to run without any commands!
echo ============================================================
echo.

REM Show friendly success popup
powershell -Command "[System.Reflection.Assembly]::LoadWithPartialName('System.Windows.Forms'); [System.Windows.Forms.MessageBox]::Show('Budie has been successfully installed!`n`nA shortcut named ''Budie'' is now on your Desktop.`nSimply double-click the icon anytime to start the app without any commands.', 'Budie - Installation Complete', [System.Windows.Forms.MessageBoxButtons]::OK, [System.Windows.Forms.MessageBoxIcon]::Information)" >nul 2>&1

echo Press any key to launch Budie now, or close this window.
pause >nul
start "" "%~dp0Budie.vbs"
exit /b 0
