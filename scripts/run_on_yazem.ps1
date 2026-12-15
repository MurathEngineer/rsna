# ==============================================================================
# Nitro 5 -> SUBU YAZEM RTX GPU Uzaktan Calistirici (Tailscale SSH)
# Ornek kullanim (Nitro 5 PowerShell'den):
#   .\scripts\run_on_yazem.ps1 -Script "scripts\run_cv_pipeline.py" -SyncArtifacts
#   .\scripts\run_on_yazem.ps1 -Script "W13_RSNA_CV_Agent_Kaggle_Master.py" -SyncArtifacts
# ==============================================================================
param(
    [string]$Script = "scripts\run_cv_pipeline.py",
    [string]$ArgsLine = "",
    [string]$SshHost = "yazem",
    [string]$RemoteRepo = "C:\w14\repos\rsna",
    [string]$RemoteVenvPy = "C:\w14\rsna_w13_venv\Scripts\python.exe",
    [switch]$SyncArtifacts
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

Write-Host "[YAZEM-GPU] Baglanti kontrol ediliyor ($SshHost)..." -ForegroundColor Cyan
$PingOk = Test-NetConnection -ComputerName "100.100.111.6" -Port 22 -WarningAction SilentlyContinue
if (-not $PingOk.TcpTestSucceeded) {
    Write-Host "[CEVRIMDISI] SUBU YAZEM PC (100.100.111.6:22) su an ulasilamiyor." -ForegroundColor Yellow
    Write-Host "             Internet / Tailscale acik oldugunda tekrar deneyin veya yerelde calistirin." -ForegroundColor Yellow
    exit 2
}

Write-Host "[YAZEM-GPU] Kod guncelleniyor ve '$Script' RTX GPU uzerinde baslatiliyor..." -ForegroundColor Green
$RemoteCmd = "Set-Location '$RemoteRepo'; git pull --ff-only; `$env:PYTHONPATH='$RemoteRepo\src'; & '$RemoteVenvPy' '$Script' $ArgsLine"
& ssh $SshHost "powershell -NoProfile -Command `"$RemoteCmd`""

if ($SyncArtifacts) {
    $LocalArt = if (Test-Path "C:\w14\rsna_w13_artifacts") { "C:\w14\rsna_w13_artifacts" } elseif (Test-Path "D:\w14\rsna_w13_artifacts") { "D:\w14\rsna_w13_artifacts" } else { "C:\w14\rsna_w13_artifacts" }
    if (-not (Test-Path $LocalArt)) { New-Item -ItemType Directory -Path $LocalArt -Force | Out-Null }
    Write-Host "[YAZEM-GPU] Uretilen model/raporlar Nitro 5'e cekiliyor -> $LocalArt" -ForegroundColor Cyan
    foreach ($FileName in @("w13_cv_agent_report.json", "v61_5_live_weights.npz", "w13_deploy_vault.pt", "submission.csv")) {
        & scp "${SshHost}:C:/w14/rsna_w13_artifacts/$FileName" "$LocalArt/" 2>$null
    }
    Write-Host "[OK] Senkronizasyon tamamlandi." -ForegroundColor Green
}
