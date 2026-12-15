# ==============================================================================
# GMM Engineering / SUBU YAZEM PC - Tek Tik Yerel Kurulum & Tum Otomasyonlar
# - Windows 11 + NVIDIA RTX CUDA GPU + 32 GB RAM + C:\w14 NVMe tam optimize
# - Yerel Antigravity <-> Web Antigravity ortak workspace & Git otomatik senkron
# - MR4I Canli AI Sunucu + Cloudflare Tunnel + Windows Startup + OtoUyandir30Dk
# ==============================================================================
param(
    [string]$BaseDir = "C:\w14",
    [switch]$SkipWinget,
    [switch]$SkipRepoSync,
    [switch]$SkipVenv,
    [switch]$StartLiveNow
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Write-Section([string]$Title) {
    Write-Host ""
    Write-Host "========================================================================" -ForegroundColor Cyan
    Write-Host " $Title" -ForegroundColor Cyan
    Write-Host "========================================================================" -ForegroundColor Cyan
}

function Ensure-Dir([string]$Path) {
    if (-not (Test-Path $Path)) {
        New-Item -ItemType Directory -Path $Path -Force | Out-Null
    }
}

function Test-IsAdmin {
    $Identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $Principal = New-Object Security.Principal.WindowsPrincipal($Identity)
    return $Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Refresh-ProcessPath {
    $MachinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$MachinePath;$UserPath"
}

function Ensure-WingetPackage([string]$CommandName, [string]$WingetId, [string]$DisplayName) {
    if (Get-Command $CommandName -ErrorAction SilentlyContinue) {
        Write-Host " [OK] $DisplayName zaten kurulu." -ForegroundColor Green
        return
    }
    if ($SkipWinget) {
        Write-Host " [ATLANDI] $DisplayName yok (-SkipWinget secili)." -ForegroundColor Yellow
        return
    }
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) {
        Write-Host " [UYARI] winget bulunamadi; $DisplayName manuel kurulmali ($WingetId)." -ForegroundColor Yellow
        return
    }
    Write-Host " [KURULUYOR] $DisplayName ($WingetId)..." -ForegroundColor Yellow
    winget install --id $WingetId --exact --silent --accept-package-agreements --accept-source-agreements
    Refresh-ProcessPath
}

Write-Section "SUBU YAZEM / YENI PC TAM KURULUM VE OTOMASYON BASLATILIYOR"

$IsAdmin = Test-IsAdmin
$ReposDir = Join-Path $BaseDir "repos"
$ArtifactsDir = Join-Path $BaseDir "rsna_w13_artifacts"
$LogsDir = Join-Path $BaseDir "logs"
$VenvDir = Join-Path $BaseDir "rsna_w13_venv"

Ensure-Dir $BaseDir
Ensure-Dir $ReposDir
Ensure-Dir $ArtifactsDir
Ensure-Dir $LogsDir

# 1) Ortam Degiskeni & Donanim Tespiti
Write-Section "1/6 - Donanim (NVIDIA GPU / RAM / Disk) & Ortam Degiskenleri"
[Environment]::SetEnvironmentVariable("RSNA_W14_DIR", $BaseDir, "User")
$env:RSNA_W14_DIR = $BaseDir

$HasNvidiaGpu = $false
if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
    try {
        $GpuInfo = (& nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader 2>$null)
        if ($GpuInfo) {
            $HasNvidiaGpu = $true
            Write-Host " [GPU] NVIDIA RTX/CUDA algilandi: $GpuInfo" -ForegroundColor Green
        }
    } catch {}
}
if (-not $HasNvidiaGpu) {
    Write-Host " [INFO] NVIDIA GPU algilanmadi; kararli CPU modu kullanilacak." -ForegroundColor Yellow
}

$RamGb = [Math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB, 1)
Write-Host " [RAM] Toplam Bellek: $RamGb GB | Kok Dizin: $BaseDir | Admin: $IsAdmin" -ForegroundColor Gray

# 2) Temel Araclar (Git, GitHub CLI, Python 3.12, Node.js, Cloudflared)
Write-Section "2/6 - Temel Araclar (Git, gh, Python, Node.js, cloudflared)"
Ensure-WingetPackage -CommandName "git" -WingetId "Git.Git" -DisplayName "Git"
Ensure-WingetPackage -CommandName "gh" -WingetId "GitHub.cli" -DisplayName "GitHub CLI (gh)"
Ensure-WingetPackage -CommandName "py" -WingetId "Python.Python.3.12" -DisplayName "Python 3.12"
Ensure-WingetPackage -CommandName "node" -WingetId "OpenJS.NodeJS.LTS" -DisplayName "Node.js LTS"
Ensure-WingetPackage -CommandName "cloudflared" -WingetId "Cloudflare.cloudflared" -DisplayName "Cloudflare Tunnel (cloudflared)"

# 3) Tum MurathEngineer Repolarini Klonla / Guncelle (Yerel <-> Web Antigravity Esitleme)
Write-Section "3/6 - Tum MurathEngineer Depolari & Antigravity Workspace"
$RepoNames = @(
    "rsna",
    "gmmengineering-web",
    "mtt",
    "sarem",
    "mysql-js",
    "sql-js"
)

if (-not $SkipRepoSync) {
    $GitExe = (Get-Command git -ErrorAction SilentlyContinue).Source
    if (-not $GitExe -and (Test-Path "C:\Program Files\Git\cmd\git.exe")) {
        $GitExe = "C:\Program Files\Git\cmd\git.exe"
    }
    if ($GitExe) {
        foreach ($Name in $RepoNames) {
            $Target = Join-Path $ReposDir $Name
            $Url = "https://github.com/MurathEngineer/$Name.git"
            if (Test-Path (Join-Path $Target ".git")) {
                $Dirty = & $GitExe -C $Target status --porcelain 2>$null
                if (-not $Dirty) {
                    Write-Host " [SYNC] $Name guncelleniyor (git pull --ff-only)..." -ForegroundColor Gray
                    & $GitExe -C $Target pull --ff-only 2>&1 | Out-Null
                } else {
                    Write-Host " [KORUNDU] $Name icinde yerel degisiklik var, dokunulmadi." -ForegroundColor Yellow
                }
            } else {
                Write-Host " [CLONE] $Url -> $Target" -ForegroundColor Cyan
                & $GitExe clone $Url $Target
            }
        }
    } else {
        Write-Host " [UYARI] git bulunamadi, repo senkronizasyonu atlandi." -ForegroundColor Yellow
    }
}

$RsnaDir = Join-Path $ReposDir "rsna"
if (-not (Test-Path $RsnaDir) -and $PSScriptRoot) {
    $RsnaDir = $PSScriptRoot
}

# Multi-root Antigravity Workspace dosyasi (Web Antigravity ile birebir ayni 6 repo)
$WorkspaceFile = Join-Path $BaseDir "GMM_Antigravity_Workspace.code-workspace"
$WsFolders = @()
foreach ($Name in $RepoNames) {
    $PathCand = Join-Path $ReposDir $Name
    if (Test-Path $PathCand) {
        $WsFolders += @{ name = $Name; path = $PathCand }
    }
}
$WorkspaceObj = @{
    folders = $WsFolders
    settings = @{
        "python.defaultInterpreterPath" = (Join-Path $VenvDir "Scripts\python.exe")
        "files.autoSave" = "afterDelay"
    }
}
$WorkspaceObj | ConvertTo-Json -Depth 5 | Set-Content -Path $WorkspaceFile -Encoding UTF8
Write-Host " [OK] Antigravity Workspace hazir: $WorkspaceFile" -ForegroundColor Green

# 4) Yerel Python Venv + NVIDIA CUDA PyTorch Kurulumu
Write-Section "4/6 - Yerel Python Venv (C:\w14\rsna_w13_venv) & PyTorch CUDA"
$VenvPy = Join-Path $VenvDir "Scripts\python.exe"
if (-not $SkipVenv) {
    $PyCmd = if (Get-Command py -ErrorAction SilentlyContinue) { "py" } else { "python" }
    if (-not (Test-Path $VenvPy)) {
        Write-Host " [VENV] Olusturuluyor: $VenvDir" -ForegroundColor Cyan
        if ($PyCmd -eq "py") {
            & py -3 -m venv $VenvDir
        } else {
            & python -m venv $VenvDir
        }
    }
    & $VenvPy -m pip install --upgrade pip
    if ($HasNvidiaGpu) {
        Write-Host " [CUDA] NVIDIA RTX GPU icin CUDA 12.4 PyTorch kuruluyor..." -ForegroundColor Green
        & $VenvPy -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    }
    $ReqFile = Join-Path $RsnaDir "requirements.txt"
    if (Test-Path $ReqFile) {
        & $VenvPy -m pip install -r $ReqFile
    }
}

# Google Drive'dan (bagliysa) .tunnel_token ve model agirliklarini otomatik kopyala
Write-Section "5/6 - Google Drive Artefakt / Tunnel Token Kontrolu & Tum Otomasyonlar"
$DriveCandidates = @(
    "G:\My Drive",
    "G:\Drive'ım",
    "H:\My Drive",
    "H:\Drive'ım",
    (Join-Path $env:USERPROFILE "Google Drive"),
    "D:\w14\rsna_w13_artifacts",
    "D:\rsna_w13_artifacts"
)

$TokenDst = Join-Path $ArtifactsDir ".tunnel_token"
if (-not (Test-Path $TokenDst)) {
    foreach ($Root in $DriveCandidates) {
        if (-not (Test-Path $Root)) { continue }
        $Found = Get-ChildItem -Path $Root -Filter ".tunnel_token" -Force -Recurse -Depth 4 -ErrorAction SilentlyContinue | Select-Object -First 1
        if ($Found) {
            Copy-Item -Path $Found.FullName -Destination $TokenDst -Force
            Write-Host " [OK] .tunnel_token otomatik bulundu ve kopyalandi: $TokenDst" -ForegroundColor Green
            $SrcArtDir = $Found.DirectoryName
            foreach ($ArtName in @("v61_5_live_weights.npz", "w13_cv_agent_report.json", "w13_deploy_vault.pt")) {
                $SrcFile = Join-Path $SrcArtDir $ArtName
                $DstFile = Join-Path $ArtifactsDir $ArtName
                if ((Test-Path $SrcFile) -and (-not (Test-Path $DstFile))) {
                    Copy-Item -Path $SrcFile -Destination $DstFile -Force
                    Write-Host " [OK] Model/Rapor kopyalandi: $ArtName" -ForegroundColor Green
                }
            }
            break
        }
    }
}
if (-not (Test-Path $TokenDst)) {
    Write-Host " [NOT] .tunnel_token henuz $TokenDst konumunda yok." -ForegroundColor Yellow
    Write-Host "       Canli Cloudflare Tunnel (subu-api.gmmengineering.com) icin mevcut PC'nizdeki" -ForegroundColor Yellow
    Write-Host "       .tunnel_token dosyasini $TokenDst adresine kopyalamaniz yeterlidir." -ForegroundColor Yellow
}

# OTOMASYON 1: Windows Baslangic (MR4I Sistem Tepsisi + Gorev Yoneticisi Otomatik Baslangic)
$TrayInstaller = Join-Path $RsnaDir "scripts\install_tray_app.ps1"
$TunnelBat = Join-Path $RsnaDir "5_Canli_Sunucu_ve_Tunnel_Baslat.bat"
if (Test-Path $TrayInstaller) {
    try {
        & $TrayInstaller -Role "Auto" -NoLaunch:(-not $StartLiveNow.IsPresent)
        Write-Host " [OTOMASYON 1 OK] MR4I Sistem Tepsisi (Tray) + Task Manager Baslangic kuruldu." -ForegroundColor Green
    } catch {
        Write-Host " [UYARI] Sistem tepsisi kurulumu hata verdi: $($_.Exception.Message)" -ForegroundColor Yellow
    }
} elseif (Test-Path $TunnelBat) {
    $StartupDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup"
    $StartupLnk = Join-Path $StartupDir "MR4I_Canli_Sunucu_Startup.lnk"
    $Wsh = New-Object -ComObject WScript.Shell
    $Sc = $Wsh.CreateShortcut($StartupLnk)
    $Sc.TargetPath = "cmd.exe"
    $Sc.Arguments = "/c `"`"$TunnelBat`" startup`""
    $Sc.WorkingDirectory = $RsnaDir
    $Sc.WindowStyle = 7
    $Sc.Description = "MR4I Expert Canli PyTorch AI + Cloudflare Tunnel (SUBU YAZEM)"
    $Sc.Save()
    Write-Host " [OTOMASYON 1 OK] Windows Startup aktif: $StartupLnk" -ForegroundColor Green
}

# OTOMASYON 2: 30 Dakikada Bir Web <-> Yerel Antigravity Guvenli Git Senkronu
$SyncScript = Join-Path $RsnaDir "scripts\sync_antigravity_repos.ps1"
if (Test-Path $SyncScript) {
    try {
        $Action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass -File `"$SyncScript`" -ReposRoot `"$ReposDir`""
        $TriggerLogon = New-ScheduledTaskTrigger -AtLogOn
        $TriggerRepeat = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) -RepetitionInterval (New-TimeSpan -Minutes 30)
        $Settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew
        Register-ScheduledTask -TaskName "GMM_Antigravity_GitSync_30Dk" -Action $Action -Trigger @($TriggerLogon, $TriggerRepeat) -Settings $Settings -Description "Web ve Yerel Antigravity repolarini 30 dakikada bir guvenli senkronize eder" -Force | Out-Null
        Write-Host " [OTOMASYON 2 OK] 30 dk Git Senkron gorevi aktif: GMM_Antigravity_GitSync_30Dk" -ForegroundColor Green
    } catch {
        Write-Host " [UYARI] GMM_Antigravity_GitSync_30Dk kaydedilemedi: $($_.Exception.Message)" -ForegroundColor Yellow
    }
}

# OTOMASYON 3: 30 Dakikada Bir Otomatik Uyandirma (OtoUyandir30Dk - diger PC'lerdeki gibi)
if ($IsAdmin) {
    try {
        & powercfg /SETACVALUEINDEX SCHEME_CURRENT SUB_SLEEP RTCWAKE 1 | Out-Null
        & powercfg /SETACTIVE SCHEME_CURRENT | Out-Null
        $WakeAction = New-ScheduledTaskAction -Execute "cmd.exe" -Argument "/c exit"
        $WakeTrigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 30)
        $WakeSettings = New-ScheduledTaskSettingsSet -WakeToRun -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries
        Register-ScheduledTask -TaskName "OtoUyandir30Dk" -Action $WakeAction -Trigger $WakeTrigger -Settings $WakeSettings -User "SYSTEM" -Force | Out-Null
        Write-Host " [OTOMASYON 3 OK] 30 dk Otomatik Uyandirma aktif: OtoUyandir30Dk (RTCWAKE=1)" -ForegroundColor Green
    } catch {
        Write-Host " [UYARI] OtoUyandir30Dk kaydedilemedi: $($_.Exception.Message)" -ForegroundColor Yellow
    }
} else {
    Write-Host " [BILGI] OtoUyandir30Dk (SYSTEM RTCWAKE) icin bu betigi 'Yonetici olarak calistir' ile bir kez acin." -ForegroundColor Yellow
}

# Masaustu Kisayollari
$DesktopDir = [Environment]::GetFolderPath("Desktop")
$WshDesk = New-Object -ComObject WScript.Shell
$PanelBat = Join-Path $RsnaDir "2_Klinik_Web_Paneli_Baslat.bat"
if (Test-Path $PanelBat) {
    $L1 = $WshDesk.CreateShortcut((Join-Path $DesktopDir "MR4I Klinik Panel (Lokal).lnk"))
    $L1.TargetPath = $PanelBat
    $L1.WorkingDirectory = $RsnaDir
    $L1.Save()
}
if (Test-Path $TunnelBat) {
    $L2 = $WshDesk.CreateShortcut((Join-Path $DesktopDir "MR4I Canli Sunucu + Tunnel.lnk"))
    $L2.TargetPath = $TunnelBat
    $L2.WorkingDirectory = $RsnaDir
    $L2.Save()
}
$L3 = $WshDesk.CreateShortcut((Join-Path $DesktopDir "GMM Antigravity Workspace.lnk"))
$L3.TargetPath = $WorkspaceFile
$L3.Save()
Write-Host " [OK] Masaustu kisayollari olusturuldu." -ForegroundColor Green

# 6) Saglik Dogrulamasi (CUDA + FastAPI + RSNA Service)
Write-Section "6/6 - Sistem & GPU Saglik Dogrulamasi"
if (Test-Path $VenvPy) {
    $env:PYTHONPATH = Join-Path $RsnaDir "src"
    & $VenvPy -c "import json; from rsna_w13.deploy.service import RSNADeployService; s = RSNADeployService(); print(json.dumps(s.health(), indent=2, ensure_ascii=False))"
}

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host " TAMAMLANDI! SUBU YAZEM PC YEREL + OTOMASYON KURULUMU HAZIR." -ForegroundColor Green
Write-Host " 1) Yerel Antigravity'de su dosyayi acin: $WorkspaceFile" -ForegroundColor White
Write-Host " 2) Lokal panel icin: $PanelBat" -ForegroundColor White
Write-Host " 3) Canli tunnel icin: $TunnelBat (Windows acilisinda otomatik baslar)" -ForegroundColor White
Write-Host "========================================================================" -ForegroundColor Green

if ($StartLiveNow -and (Test-Path $TunnelBat)) {
    Start-Process -FilePath "cmd.exe" -ArgumentList "/c `"$TunnelBat`"" -WorkingDirectory $RsnaDir
}
