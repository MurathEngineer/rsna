# GMM / SUBU YAZEM - Guvenli Otomatik Git Senkronizasyon Betigi (Web <-> Yerel Antigravity)
# Calisma agaci temiz olan tum MurathEngineer repolarinda 30 dakikada bir fast-forward pull yapar.
param(
    [string]$ReposRoot = "C:\w14\repos",
    [string]$LogDir = "C:\w14\logs"
)

$ErrorActionPreference = "Continue"
if (-not (Test-Path $LogDir)) {
    New-Item -ItemType Directory -Path $LogDir -Force | Out-Null
}
$LogFile = Join-Path $LogDir "git_sync.log"
$Stamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"

function Write-SyncLog([string]$Msg) {
    Add-Content -Path $LogFile -Value "[$Stamp] $Msg" -Encoding UTF8
}

$GitExe = (Get-Command git -ErrorAction SilentlyContinue).Source
if (-not $GitExe -and (Test-Path "C:\Program Files\Git\cmd\git.exe")) {
    $GitExe = "C:\Program Files\Git\cmd\git.exe"
}
if (-not $GitExe) {
    Write-SyncLog "SKIP: git bulunamadi."
    exit 0
}

if (-not (Test-Path $ReposRoot)) {
    Write-SyncLog "SKIP: ReposRoot yok ($ReposRoot)."
    exit 0
}

$Repos = Get-ChildItem -Path $ReposRoot -Directory -ErrorAction SilentlyContinue
foreach ($Dir in $Repos) {
    if (-not (Test-Path (Join-Path $Dir.FullName ".git"))) { continue }
    try {
        $Status = & $GitExe -C $Dir.FullName status --porcelain 2>$null
        if ($Status) {
            Write-SyncLog "HOLD [$($Dir.Name)]: Yerel degisiklik var, pull atlandi."
            continue
        }
        $Out = & $GitExe -C $Dir.FullName pull --ff-only 2>&1
        $OneLine = ($Out | Out-String).Trim() -replace "\r?\n", " | "
        Write-SyncLog "OK [$($Dir.Name)]: $OneLine"
    } catch {
        Write-SyncLog "ERR [$($Dir.Name)]: $($_.Exception.Message)"
    }
}
