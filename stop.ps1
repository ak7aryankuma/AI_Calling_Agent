# ==============================================================================
# EstateVoice AI — Stop Local Server on Port 8000
# ==============================================================================

Write-Host "[INFO] Finding process listening on port 8000..." -ForegroundColor Cyan

$connections = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue

if ($connections) {
    foreach ($conn in $connections) {
        $pidToKill = $conn.OwningProcess
        Write-Host "[INFO] Terminating PID $pidToKill..." -ForegroundColor Yellow
        Stop-Process -Id $pidToKill -Force -ErrorAction SilentlyContinue
    }
    Write-Host "[OK] EstateVoice AI server stopped." -ForegroundColor Green
} else {
    Write-Host "[INFO] No server was listening on port 8000." -ForegroundColor Gray
}
