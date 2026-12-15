# ==============================================================================
# SUBU YAZEM (100.100.111.6) <-> Acer Nitro 5 'g' (100.75.116.102)
# Arka Plan RTX GPU Destek Agi - Tek Tik Otomatik Kurulum
#
# Ayni betik iki PC'de de calisir ve Tailscale IP'sinden rolunu otomatik anlar:
#  - yazem (100.100.111.6) -> Arka plan RTX GPU Destek Sunucusu (yalnizca Tailnet 100.64.0.0/10)
#  - Nitro 5 'g'           -> Ana istemci (internet/Tailscale acikken GPU islerini yazem'e aktarir,
#                             kapaliyken sifir hata ile kendi yerel CPU'sunda calismaya devam eder)
# ==============================================================================
param(
    [ValidateSet("Auto", "YazemWorker", "NitroClient")]
    [string]$Role = "Auto",
    [string]$YazemTailscaleIp = "100.100.111.6",
    [string]$YazemSshUser = "",
    [int]$WorkerPort = 8000
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Write-Section([string]$Title) {
    Write-Host ""
    Write-Host "========================================================================" -ForegroundColor Cyan
    Write-Host " $Title" -ForegroundColor Cyan
    Write-Host "========================================================================" -ForegroundColor Cyan
}

function Test-IsAdmin {
    $Identity = [Security.Principal.WindowsIdentity]::GetCurrent()
    $Principal = New-Object Security.Principal.WindowsPrincipal($Identity)
    return $Principal.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)
}

function Get-TailscaleIp {
    $TsExe = (Get-Command tailscale -ErrorAction SilentlyContinue).Source
    if (-not $TsExe -and (Test-Path "C:\Program Files\Tailscale\tailscale.exe")) {
        $TsExe = "C:\Program Files\Tailscale\tailscale.exe"
    }
    if (-not $TsExe) { return "" }
    try {
        $Out = & $TsExe ip -4 2>$null
        if ($Out) { return ($Out | Select-Object -First 1).Trim() }
    } catch {}
    return ""
}

function Find-RsnaRepoDir([string]$ScriptRootDir) {
    $Candidates = @()
    if ($ScriptRootDir) { $Candidates += $ScriptRootDir }
    $Candidates += @(
        "C:\w14\repos\rsna",
        "D:\w14\repos\rsna",
        "D:\w14\rsna",
        "D:\rsna",
        "W:\rsna"
    )
    foreach ($C in $Candidates) {
        if ($C -and (Test-Path (Join-Path $C "src\rsna_w13\deploy\app.py"))) {
            return $C
        }
    }
    return "C:\w14\repos\rsna"
}

$MyTsIp = Get-TailscaleIp
$MyHost = $env:COMPUTERNAME
$RsnaDir = Find-RsnaRepoDir -ScriptRootDir $PSScriptRoot

if ($Role -eq "Auto") {
    if ($MyTsIp -eq $YazemTailscaleIp -or $MyHost -match "yazem") {
        $Role = "YazemWorker"
    } else {
        $Role = "NitroClient"
    }
}

Write-Section "TAILSCALE ARKA PLAN GPU DESTEK KURULUMU | ROL: $Role"
Write-Host " Bilgisayar   : $MyHost (Kullanici: $env:USERNAME)" -ForegroundColor Gray
Write-Host " Tailscale IP : $(if ($MyTsIp) { $MyTsIp } else { 'Bulunamadi - Tailscale acik mi?' })" -ForegroundColor Gray
Write-Host " RSNA Repo    : $RsnaDir" -ForegroundColor Gray

# Repoyu klonla veya en son surume cek (temizse; git stderr'i hata sayma)
$GitExe = (Get-Command git -ErrorAction SilentlyContinue).Source
if (-not $GitExe -and (Test-Path "C:\Program Files\Git\cmd\git.exe")) {
    $GitExe = "C:\Program Files\Git\cmd\git.exe"
}
if ($GitExe) {
    $PrevEap = $ErrorActionPreference
    $ErrorActionPreference = "Continue"
    try {
        if (-not (Test-Path (Join-Path $RsnaDir ".git"))) {
            $ParentDir = Split-Path -Parent $RsnaDir
            if ($ParentDir -and -not (Test-Path $ParentDir)) {
                New-Item -ItemType Directory -Path $ParentDir -Force | Out-Null
            }
            Write-Host " [CLONE] RSNA deposu indiriliyor -> $RsnaDir ..." -ForegroundColor Cyan
            & $GitExe clone "https://github.com/MurathEngineer/rsna.git" $RsnaDir 2>&1 | Out-Null
        } else {
            $Dirty = & $GitExe -C $RsnaDir status --porcelain 2>$null
            if (-not $Dirty) {
                Write-Host " [SYNC] RSNA deposu guncelleniyor (git pull --ff-only)..." -ForegroundColor Gray
                & $GitExe -C $RsnaDir pull --ff-only 2>&1 | Out-Null
            }
        }
    } catch {}
    $ErrorActionPreference = $PrevEap
}

if ($Role -eq "YazemWorker") {
    # ==========================================================================
    # ROL A: SUBU YAZEM PC (ARKA PLAN RTX GPU DESTEK SUNUCUSU)
    # ==========================================================================
    Write-Section "1/4 - Tailscale-Only Guvenlik Duvari (100.64.0.0/10)"
    if (Test-IsAdmin) {
        # Yalnizca ozel Tailscale agindan (Nitro 5 + P30 Pro) erisim izni; kampus LAN kapali
        $Rules = @(
            @{ Name = "RSNA-Yazem-GPU-Worker-Tailscale"; Port = $WorkerPort; Display = "RSNA YAZEM RTX GPU Worker (Tailscale Only)" },
            @{ Name = "Ollama-Yazem-GPU-Tailscale"; Port = 11434; Display = "Ollama YAZEM RTX GPU (Tailscale Only)" }
        )
        foreach ($R in $Rules) {
            $Existing = Get-NetFirewallRule -Name $R.Name -ErrorAction SilentlyContinue
            if ($Existing) { Remove-NetFirewallRule -Name $R.Name -ErrorAction SilentlyContinue }
            New-NetFirewallRule `
                -Name $R.Name `
                -DisplayName $R.Display `
                -Enabled True `
                -Direction Inbound `
                -Protocol TCP `
                -LocalPort $R.Port `
                -RemoteAddress "100.64.0.0/10" `
                -Action Allow | Out-Null
            Write-Host " [OK] Firewall kurali aktif (yalnizca Tailnet): TCP $($R.Port)" -ForegroundColor Green
        }
        # Prizde uyku engelle
        & powercfg /change standby-timeout-ac 0 | Out-Null
        & powercfg /change hibernate-timeout-ac 0 | Out-Null
        Write-Host " [OK] Prizde uyku kapatildi." -ForegroundColor Green
    } else {
        Write-Host " [UYARI] Firewall kurallari icin PowerShell'i 'Yonetici olarak calistir' ile acmaniz gerekir!" -ForegroundColor Yellow
    }

    Write-Section "2/4 - Ortam Degiskenleri (GPU Worker Modu)"
    [Environment]::SetEnvironmentVariable("RSNA_BIND_HOST", "0.0.0.0", "User")
    [Environment]::SetEnvironmentVariable("RSNA_GPU_WORKER_URL", $null, "User")
    $env:RSNA_BIND_HOST = "0.0.0.0"
    $env:RSNA_GPU_WORKER_URL = ""
    Write-Host " [OK] RSNA_BIND_HOST=0.0.0.0 | RSNA_GPU_WORKER_URL temizlendi (saf GPU iscisi)." -ForegroundColor Green

    Write-Section "3/4 - Sistem Tepsisi (Tray) + Gorev Yoneticisi Otomatik Baslangic"
    $TrayInstaller = Join-Path $RsnaDir "scripts\install_tray_app.ps1"
    if (Test-Path $TrayInstaller) {
        & $TrayInstaller -Role "YazemWorker" -YazemTailscaleIp $YazemTailscaleIp -Port $WorkerPort
    } else {
        $StartupDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup"
        $OldTunnelLnk = Join-Path $StartupDir "MR4I_Canli_Sunucu_Startup.lnk"
        if (Test-Path $OldTunnelLnk) {
            Remove-Item $OldTunnelLnk -Force -ErrorAction SilentlyContinue
        }
        $WorkerBat = Join-Path $RsnaDir "scripts\start_yazem_gpu_worker.bat"
        if (-not (Test-Path $WorkerBat)) {
            Write-Host " [HATA] $WorkerBat bulunamadi! Once 8_Yeni_PC_Tam_Kurulum_ve_Otomasyon.ps1 calistirin." -ForegroundColor Red
            exit 1
        }
        $WorkerLnk = Join-Path $StartupDir "MR4I_Yazem_GPU_Destek_Startup.lnk"
        $Wsh = New-Object -ComObject WScript.Shell
        $Sc = $Wsh.CreateShortcut($WorkerLnk)
        $Sc.TargetPath = "cmd.exe"
        $Sc.Arguments = "/c `"`"$WorkerBat`" startup`""
        $Sc.WorkingDirectory = $RsnaDir
        $Sc.WindowStyle = 7
        $Sc.Description = "SUBU YAZEM Arka Plan RTX GPU Destek Motoru (Tailscale -> Nitro 5)"
        $Sc.Save()
        Start-Process -FilePath "cmd.exe" -ArgumentList "/c `"`"$WorkerBat`" startup`"" -WorkingDirectory $RsnaDir -WindowStyle Minimized
    }

    Write-Section "4/4 - SUBU YAZEM RTX GPU Destek Ozeti"
    Write-Host "========================================================================" -ForegroundColor Green
    Write-Host " SUBU YAZEM ARKA PLAN GPU DESTEK SUNUCUSU HAZIR!" -ForegroundColor Green
    Write-Host " - Tailscale Adresi : http://$YazemTailscaleIp`:$WorkerPort" -ForegroundColor White
    Write-Host " - Sistem Tepsisi   : Sag alt saat yaninda MR4I simgesi (cift tik = canli log)" -ForegroundColor White
    Write-Host " - Gorev Yoneticisi : MR4I AI & RTX GPU Motoru (Islemler + Baslangic)" -ForegroundColor White
    Write-Host " - SSH Kullanici    : $env:USERNAME" -ForegroundColor White
    Write-Host " - Simdi Nitro 5 ('g') uzerinde ayni komutu calistirarak baglayin." -ForegroundColor White
    Write-Host "========================================================================" -ForegroundColor Green
}
else {
    # ==========================================================================
    # ROL B: ACER NITRO 5 'g' (ANA ISTEMCI - OTOMATIK RTX GPU OFFLOAD + TRAY)
    # ==========================================================================
    Write-Section "1/5 - Nitro 5 Otomatik Arka Plan GPU Offload Ayari"
    $WorkerUrl = "http://${YazemTailscaleIp}:${WorkerPort}"
    [Environment]::SetEnvironmentVariable("RSNA_GPU_WORKER_URL", $WorkerUrl, "User")
    $env:RSNA_GPU_WORKER_URL = $WorkerUrl
    Write-Host " [OK] RSNA_GPU_WORKER_URL=$WorkerUrl (kalici olarak kaydedildi)" -ForegroundColor Green
    Write-Host "      Internet + Tailscale acikken MR analiz & Grad-CAM otomatik YAZEM RTX GPU'da calisir," -ForegroundColor Gray
    Write-Host "      internet kesilince sifir hata ile Nitro 5 yereline duser." -ForegroundColor Gray

    Write-Section "2/5 - SSH Config (Host yazem -> $YazemTailscaleIp)"
    $SshDir = Join-Path $env:USERPROFILE ".ssh"
    if (-not (Test-Path $SshDir)) { New-Item -ItemType Directory -Path $SshDir -Force | Out-Null }
    $IdPath = Join-Path $SshDir "id_ed25519"
    if (-not (Test-Path $IdPath)) {
        Start-Process -FilePath "ssh-keygen.exe" -ArgumentList "-t ed25519 -f `"$IdPath`" -N `"`" -C nitro5-g" -Wait -NoNewWindow
        Write-Host " [OK] Nitro 5 Ed25519 SSH anahtari olusturuldu: $IdPath.pub" -ForegroundColor Green
    }

    $CfgPath = Join-Path $SshDir "config"
    $ExistingCfg = if (Test-Path $CfgPath) { Get-Content $CfgPath -Raw } else { "" }
    $UserLine = if ($YazemSshUser) { "    User $YazemSshUser`r`n" } else { "" }
    if ($ExistingCfg -notmatch "(?m)^Host\s+yazem\b") {
        $Block = "`r`n# SUBU YAZEM RTX Desktop (Tailscale)`r`nHost yazem`r`n    HostName $YazemTailscaleIp`r`n${UserLine}    Port 22`r`n    ServerAliveInterval 30`r`n    ServerAliveCountMax 3`r`n"
        Add-Content -Path $CfgPath -Value $Block -Encoding utf8
        Write-Host " [OK] 'Host yazem' eklendi: $CfgPath" -ForegroundColor Green
    } else {
        Write-Host " [OK] 'Host yazem' zaten $CfgPath icinde mevcut." -ForegroundColor Green
    }

    Write-Section "3/5 - Masaustu Hizli Erisim Kisayolu"
    $DeskUrl = Join-Path ([Environment]::GetFolderPath("Desktop")) "YAZEM RTX GPU Paneli.url"
    Set-Content -Path $DeskUrl -Value "[InternetShortcut]`r`nURL=$WorkerUrl`r`n" -Encoding ascii
    Write-Host " [OK] Masaustu kisayolu eklendi: $DeskUrl" -ForegroundColor Green

    Write-Section "4/5 - Nitro 5 Sistem Tepsisi (Tray) + Gorev Yoneticisi Otomatik Baslangic"
    $TrayInstaller = Join-Path $RsnaDir "scripts\install_tray_app.ps1"
    if (Test-Path $TrayInstaller) {
        & $TrayInstaller -Role "NitroClient" -YazemTailscaleIp $YazemTailscaleIp -Port $WorkerPort
    } else {
        Write-Host " [UYARI] $TrayInstaller bulunamadi; sistem tepsisi kurulumu atlandi." -ForegroundColor Yellow
    }

    Write-Section "5/5 - Canli Tailscale Baglanti & RTX GPU Testi"
    try {
        $Health = Invoke-RestMethod -Uri "$WorkerUrl/health" -TimeoutSec 4
        Write-Host " [BASARILI] YAZEM RTX GPU DESTEGI CANLI!" -ForegroundColor Green
        Write-Host "            Cihaz: $($Health.device) | GPU: $($Health.gpu_name) ($($Health.gpu_vram_gb) GB VRAM) | Model: $($Health.model_version)" -ForegroundColor Green
    } catch {
        Write-Host " [BEKLEMEDE] $WorkerUrl su an yanit vermedi." -ForegroundColor Yellow
        Write-Host "             SUBU YAZEM PC'de bu betigi (Yonetici PowerShell ile) calistirdiginizda otomatik baglanacaktir." -ForegroundColor Yellow
    }

    if (Test-Path "$IdPath.pub") {
        $PubKey = (Get-Content "$IdPath.pub" -Raw).Trim()
        Write-Host ""
        Write-Host " [SIFRESIZ SSH ICIN] Nitro 5 public key'iniz:" -ForegroundColor Cyan
        Write-Host " $PubKey" -ForegroundColor White
    }

    Write-Host ""
    Write-Host "========================================================================" -ForegroundColor Green
    Write-Host " NITRO 5 ('g') -> SUBU YAZEM RTX GPU DESTEGI + SISTEM TEPSISI HAZIR!" -ForegroundColor Green
    Write-Host " - Sistem Tepsisi   : Sag alt saat yaninda MR4I simgesi (cift tik = canli log)" -ForegroundColor White
    Write-Host " - Gorev Yoneticisi : MR4I AI & RTX GPU Motoru (Islemler + Baslangic)" -ForegroundColor White
    Write-Host " - Agir egitim/CV   : .\scripts\run_on_yazem.ps1 -Script 'scripts\run_cv_pipeline.py' -SyncArtifacts" -ForegroundColor White
    Write-Host " - Uzaktan Antigrav : Remote-SSH -> 'yazem'" -ForegroundColor White
    Write-Host "========================================================================" -ForegroundColor Green
}
