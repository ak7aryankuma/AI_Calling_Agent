@echo off
REM ==============================================================================
REM EstateVoice AI — Local Windows Startup Script ($0 Local Architecture)
REM ==============================================================================

echo ==============================================================================
echo   EstateVoice AI — Initializing Local Voice Assistant
echo ==============================================================================

REM 1. Check Python existence
python --version >nul 2>&1
if %ERRORLEVEL% neq 0 (
    echo [ERROR] Python is not installed or not found on PATH.
    echo Please install Python 3.10+ from python.org and add it to PATH.
    pause
    exit /b 1
)

REM 2. Run Preflight Environment Verification
echo [INFO] Running preflight environment verification...
python scripts\verify_environment.py
if %ERRORLEVEL% neq 0 (
    echo [WARN] Preflight reported missing items or warnings above.
)

REM 3. Launch Backend Server
echo.
echo ==============================================================================
echo   Starting EstateVoice AI FastAPI Server on http://127.0.0.1:8000
echo.
echo   • Interactive Voice UI:       http://127.0.0.1:8000/ui
echo   • Monitoring Dashboard:       http://127.0.0.1:8000/dashboard
echo   • Swagger API Documentation:  http://127.0.0.1:8000/docs
echo ==============================================================================
echo Press Ctrl+C to stop the server anytime.
echo.

python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
