@echo off
REM ==============================================================================
REM EstateVoice AI — Stop Local Server on Port 8000
REM ==============================================================================

echo [INFO] Stopping EstateVoice AI server running on port 8000...
for /f "tokens=5" %%a in ('netstat -aon ^| find ":8000" ^| find "LISTENING"') do (
    echo [INFO] Terminating PID %%a...
    taskkill /F /PID %%a >nul 2>&1
)
echo [OK] EstateVoice AI server stopped.
