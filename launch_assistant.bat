@echo off
setlocal
title Government Schemes RAG Assistant

cd /d "%~dp0"

where ollama >nul 2>&1
if errorlevel 1 (
    echo Ollama was not found in PATH.
    echo Install Ollama and try again.
    pause
    exit /b 1
)

echo Starting Ollama server...
start "Ollama Server" ollama serve
timeout /t 2 /nobreak >nul

set "PYTHON="
if exist ".venv-gpu\Scripts\python.exe" set "PYTHON=%~dp0.venv-gpu\Scripts\python.exe"
if not defined PYTHON if exist ".venv\Scripts\python.exe" set "PYTHON=%~dp0.venv\Scripts\python.exe"

if not defined PYTHON (
    echo No project virtual environment was found.
    echo Creating a .venv environment...
    py -3 -m venv ".venv"
    if errorlevel 1 (
        echo.
        echo Could not create the virtual environment. Install Python 3 and try again.
        pause
        exit /b 1
    )
    set "PYTHON=%~dp0.venv\Scripts\python.exe"

    echo Installing project dependencies...
    "%PYTHON%" -m pip install --upgrade pip
    "%PYTHON%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo Dependency installation failed. Check the error above.
        pause
        exit /b 1
    )
)

echo Starting Government Schemes RAG Assistant...
"%PYTHON%" -m streamlit run app.py

if errorlevel 1 (
    echo.
    echo The assistant stopped with an error. Check Ollama and the message above.
    pause
)

endlocal
