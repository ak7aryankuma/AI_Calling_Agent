# ==============================================================================
# EstateVoice AI — PowerShell Startup Script ($0 Local Architecture)
# ==============================================================================

Write-Host "==============================================================================" -ForegroundColor Cyan
Write-Host "  EstateVoice AI — Initializing Local Voice Assistant" -ForegroundColor Cyan
Write-Host "==============================================================================" -ForegroundColor Cyan

# 1. Check Python
try {
    $pyVer = & python --version 2>&1
    Write-Host "[OK] Detected runtime: $pyVer" -ForegroundColor Green
} catch {
    Write-Host "[ERROR] Python is not installed or not found on PATH." -ForegroundColor Red
    Write-Host "Please install Python 3.10+ from python.org and add it to PATH." -ForegroundColor Yellow
    exit 1
}

# 2. Run Preflight Check
Write-Host "[INFO] Running preflight environment verification..." -ForegroundColor Gray
& python scripts/verify_environment.py
if ($LASTEXITCODE -ne 0) {
    Write-Host "[WARN] Preflight checks reported warnings or missing files." -ForegroundColor Yellow
}

# 3. Launch Backend Server
Write-Host ""
Write-Host "==============================================================================" -ForegroundColor Green
Write-Host "  Starting EstateVoice AI FastAPI Server on http://127.0.0.1:8000" -ForegroundColor Green
Write-Host ""
Write-Host "  • Interactive Voice UI:       http://127.0.0.1:8000/ui" -ForegroundColor White
Write-Host "  • Monitoring Dashboard:       http://127.0.0.1:8000/dashboard" -ForegroundColor White
Write-Host "  • Swagger API Documentation:  http://127.0.0.1:8000/docs" -ForegroundColor White
Write-Host "==============================================================================" -ForegroundColor Green
Write-Host "Press Ctrl+C to stop the server anytime.`n" -ForegroundColor Gray

& python -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
