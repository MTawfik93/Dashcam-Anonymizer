@echo off
rem Double-click launcher for Windows: runs start_app.sh with Git Bash.
set "GITBASH=%ProgramFiles%\Git\bin\bash.exe"
if not exist "%GITBASH%" set "GITBASH=%LocalAppData%\Programs\Git\bin\bash.exe"
if not exist "%GITBASH%" (
    echo Git Bash was not found. Install Git for Windows, or run: python app.py --open
    pause
    exit /b 1
)
"%GITBASH%" "%~dp0start_app.sh"
pause
