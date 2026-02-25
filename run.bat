@echo off
setlocal

set "VENV_DIR=%~dp0.venv"
set "KURISU_DIR=%~dp0"
set "PYTHON=python"

:: ── Check Python is available ──────────────────────────────────────────
%PYTHON% --version >nul 2>&1
if errorlevel 1 (
    echo [ERROR] Python not found in PATH. Install Python 3.10+ and try again.
    exit /b 1
)

:: ── Create venv if it doesn't exist ────────────────────────────────────
if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo [kurisu] Creating virtual environment...
    %PYTHON% -m venv "%VENV_DIR%"
    if errorlevel 1 (
        echo [ERROR] Failed to create virtual environment.
        exit /b 1
    )
    echo [kurisu] Virtual environment created.
)

:: ── Activate venv ──────────────────────────────────────────────────────
call "%VENV_DIR%\Scripts\activate.bat"

:: ── Install dependencies on first run ──────────────────────────────────
if not exist "%VENV_DIR%\.installed" (
    echo [kurisu] Installing dependencies...
    pip install pydantic Pillow torch transformers opencv-python "scenedetect[opencv]" openai-whisper
    if errorlevel 1 (
        echo [ERROR] pip install failed.
        exit /b 1
    )
    echo.> "%VENV_DIR%\.installed"
    echo [kurisu] Installation complete.
)

:: ── Run kurisu (add project dir to PYTHONPATH so imports work) ─────────
set "PYTHONPATH=%KURISU_DIR%;%PYTHONPATH%"
python -m kurisu %*
