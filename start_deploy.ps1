# RSNA W13 Tek Tık Klinik Deploy Başlatıcı (Windows PowerShell)
param(
    [int]$Port = 8000,
    [switch]$RunCVFirst
)

$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$Py = "D:\w14\rsna_w13_venv\Scripts\python.exe"
if (-not (Test-Path $Py)) {
    $Py = "D:\rsna_w13_venv\Scripts\python.exe"
}
if (-not (Test-Path $Py)) {
    $Py = "python"
}
$env:PYTHONPATH = Join-Path $ProjectRoot "src"
$env:OPENBLAS_NUM_THREADS = "2"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"

if ($RunCVFirst) {
    Write-Host "[1/2] Sızıntısız 5-Fold CV + Çoklu Ajan motoru çalıştırılıyor..." -ForegroundColor Cyan
    & $Py (Join-Path $ProjectRoot "scripts\run_cv_pipeline.py")
}

Write-Host "[DEPLOY] Klinik Web Paneli & REST API başlatılıyor: http://127.0.0.1:$Port" -ForegroundColor Green
Write-Host "         Swagger API Dokümantasyonu: http://127.0.0.1:$Port/docs" -ForegroundColor Gray
& $Py -m uvicorn rsna_w13.deploy.app:app --host 127.0.0.1 --port $Port
