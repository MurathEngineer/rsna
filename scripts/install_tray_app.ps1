# ==============================================================================
# MR4I AI & RTX GPU Motoru — Windows Sistem Tepsisi (Tray) + Otomatik Baslangic
#
# SUBU YAZEM PC (100.100.111.6) ve Acer Nitro 5 ('g') icin tek ortak kurulum:
#  - Yerlesik Windows .NET 4.x csc.exe ile saf native EXE derler (ek paket yok!)
#  - Gorev Yoneticisi (Task Manager) -> Islemler & Baslangic Uygulamalari'nda
#    "MR4I AI & RTX GPU Motoru" (MR4I_Motor_Tray.exe) olarak net gorunur
#  - Siyah CMD penceresi acmadan Sistem Tepsisi'nde (saat yani) calisir
#  - Cift tikla canli log/durum penceresi acilir; Kucult / X ile tepsiye doner
#  - Windows acilisinda otomatik baslar, cokerse 5 sn icinde kendini yeniler
# ==============================================================================
param(
    [ValidateSet("Auto", "YazemWorker", "NitroClient")]
    [string]$Role = "Auto",
    [string]$YazemTailscaleIp = "100.100.111.6",
    [int]$Port = 8000,
    [switch]$NoTunnel,
    [switch]$NoLaunch,
    [switch]$ShowWindowOnLaunch
)

$ErrorActionPreference = "Stop"
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8

function Write-Section([string]$Title) {
    Write-Host ""
    Write-Host "========================================================================" -ForegroundColor Cyan
    Write-Host " $Title" -ForegroundColor Cyan
    Write-Host "========================================================================" -ForegroundColor Cyan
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

function Find-RsnaRepoDir([string]$ScriptDir) {
    $Candidates = @()
    if ($ScriptDir) {
        $Candidates += (Split-Path -Parent $ScriptDir)
        $Candidates += $ScriptDir
    }
    $Candidates += @(
        "C:\w14\repos\rsna",
        "D:\w14\repos\rsna",
        "D:\w14\rsna",
        "D:\rsna",
        "W:\rsna"
    )
    foreach ($C in $Candidates) {
        if ($C -and (Test-Path (Join-Path $C "src\rsna_w13\deploy\app.py"))) {
            return (Resolve-Path $C).Path
        }
    }
    return "C:\w14\repos\rsna"
}

function New-Mr4iIconFile([string]$OutIcoPath, [bool]$IsYazem) {
    Add-Type -AssemblyName System.Drawing
    $Bmp = New-Object System.Drawing.Bitmap(32, 32)
    $G = [System.Drawing.Graphics]::FromImage($Bmp)
    $G.SmoothingMode = [System.Drawing.Drawing2D.SmoothingMode]::AntiAlias
    $G.Clear([System.Drawing.Color]::Transparent)

    $Accent = if ($IsYazem) { [System.Drawing.Color]::FromArgb(16, 185, 129) } else { [System.Drawing.Color]::FromArgb(56, 189, 248) }
    $BgBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::FromArgb(15, 23, 42))
    $BorderPen = New-Object System.Drawing.Pen($Accent, 2.5)
    $Font = New-Object System.Drawing.Font("Segoe UI", 13.5, [System.Drawing.FontStyle]::Bold, [System.Drawing.GraphicsUnit]::Pixel)
    $TextBrush = New-Object System.Drawing.SolidBrush([System.Drawing.Color]::White)
    $DotBrush = New-Object System.Drawing.SolidBrush($Accent)
    $Sf = New-Object System.Drawing.StringFormat
    $Sf.Alignment = [System.Drawing.StringAlignment]::Center
    $Sf.LineAlignment = [System.Drawing.StringAlignment]::Center

    $G.FillEllipse($BgBrush, 1, 1, 30, 30)
    $G.DrawEllipse($BorderPen, 2, 2, 28, 28)
    $Letter = if ($IsYazem) { "G" } else { "M" }
    $Rect = New-Object System.Drawing.RectangleF(0, 1, 32, 30)
    $G.DrawString($Letter, $Font, $TextBrush, $Rect, $Sf)
    $G.FillEllipse($DotBrush, 21, 21, 9, 9)

    $PngMs = New-Object System.IO.MemoryStream
    $Bmp.Save($PngMs, [System.Drawing.Imaging.ImageFormat]::Png)
    $PngBytes = $PngMs.ToArray()

    $Fs = [System.IO.File]::Open($OutIcoPath, [System.IO.FileMode]::Create)
    $Bw = New-Object System.IO.BinaryWriter($Fs)
    # ICONDIR (6 bytes)
    $Bw.Write([UInt16]0)
    $Bw.Write([UInt16]1)
    $Bw.Write([UInt16]1)
    # ICONDIRENTRY (16 bytes)
    $Bw.Write([byte]32)
    $Bw.Write([byte]32)
    $Bw.Write([byte]0)
    $Bw.Write([byte]0)
    $Bw.Write([UInt16]1)
    $Bw.Write([UInt16]32)
    $Bw.Write([UInt32]$PngBytes.Length)
    $Bw.Write([UInt32]22)
    # PNG payload
    $Bw.Write($PngBytes)
    $Bw.Flush()
    $Bw.Close()
    $Fs.Close()

    $PngMs.Dispose()
    $Sf.Dispose()
    $DotBrush.Dispose()
    $TextBrush.Dispose()
    $Font.Dispose()
    $BorderPen.Dispose()
    $BgBrush.Dispose()
    $G.Dispose()
    $Bmp.Dispose()
}

$RsnaDir = Find-RsnaRepoDir -ScriptDir $PSScriptRoot
$MyTsIp = Get-TailscaleIp
$MyHost = $env:COMPUTERNAME

if ($Role -eq "Auto") {
    if ($MyTsIp -eq $YazemTailscaleIp -or $MyHost -match "yazem") {
        $Role = "YazemWorker"
    } else {
        $Role = "NitroClient"
    }
}

$IsYazem = ($Role -eq "YazemWorker")
$SourceCs = Join-Path $RsnaDir "scripts\tray\MR4I_Motor_Tray.cs"
if (-not (Test-Path $SourceCs)) {
    Write-Host " [HATA] Kaynak dosya bulunamadi: $SourceCs" -ForegroundColor Red
    exit 1
}

$InstallDir = Join-Path $env:LOCALAPPDATA "MR4I"
$LogsDir = Join-Path $InstallDir "logs"
New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
New-Item -ItemType Directory -Path $LogsDir -Force | Out-Null

$ExePath = Join-Path $InstallDir "MR4I_Motor_Tray.exe"
$IcoPath = Join-Path $InstallDir "mr4i_tray.ico"
$CfgPath = Join-Path $InstallDir "tray_config.json"

Write-Section "MR4I SISTEM TEPSISI (TRAY) MOTORU KURULUMU | ROL: $Role"
Write-Host " Bilgisayar   : $MyHost (Kullanici: $env:USERNAME)" -ForegroundColor Gray
Write-Host " Tailscale IP : $(if ($MyTsIp) { $MyTsIp } else { 'Bulunamadi / Kapali' })" -ForegroundColor Gray
Write-Host " RSNA Repo    : $RsnaDir" -ForegroundColor Gray
Write-Host " Hedef EXE    : $ExePath" -ForegroundColor Gray

# 1) Eski calisan tray uygulamasini ve eski CMD worker dongulerini temizle
Write-Section "1/4 - Mevcut Sureclerin Temizlenmesi & Native EXE Derleme"
$RunningTray = Get-Process -Name "MR4I_Motor_Tray" -ErrorAction SilentlyContinue
if ($RunningTray) {
    Write-Host " [BILGI] Calisan eski MR4I_Motor_Tray.exe kapatiliyor..." -ForegroundColor Yellow
    $RunningTray | Stop-Process -Force -ErrorAction SilentlyContinue
    Start-Sleep -Seconds 2
}

# Eski siyah CMD donguleri (start_yazem_gpu_worker.bat / 5_Canli_Sunucu...) aciksa kapat ki port 8000 cakismasin
try {
    $OldCmds = Get-CimInstance Win32_Process -Filter "Name='cmd.exe'" -ErrorAction SilentlyContinue | Where-Object {
        $_.CommandLine -and (
            $_.CommandLine -match "start_yazem_gpu_worker\.bat" -or
            $_.CommandLine -match "start_fastapi_worker\.bat" -or
            $_.CommandLine -match "5_Canli_Sunucu_ve_Tunnel_Baslat\.bat"
        )
    }
    foreach ($Oc in $OldCmds) {
        if ($Oc.ProcessId -and $Oc.ProcessId -ne $PID) {
            Write-Host " [TEMIZLENDI] Eski siyah CMD motor penceresi kapatiliyor (PID $($Oc.ProcessId))..." -ForegroundColor Yellow
            Stop-Process -Id $Oc.ProcessId -Force -ErrorAction SilentlyContinue
        }
    }
} catch {}

# Ikon uret
$UseIcon = $false
try {
    New-Mr4iIconFile -OutIcoPath $IcoPath -IsYazem $IsYazem
    if (Test-Path $IcoPath) { $UseIcon = $true }
} catch {
    Write-Host " [NOT] Ozel ikon olusturulamadi, varsayilan ikon kullanilacak." -ForegroundColor Yellow
}

# Yerlesik .NET Framework 4.x csc.exe bul
$CscCandidates = @(
    "C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
    "C:\Windows\Microsoft.NET\Framework\v4.0.30319\csc.exe"
)
$CscExe = $CscCandidates | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $CscExe) {
    Write-Host " [HATA] .NET Framework 4.x csc.exe bulunamadi!" -ForegroundColor Red
    exit 1
}

$CscArgs = @(
    "/nologo",
    "/target:winexe",
    "/optimize+",
    "/utf8output",
    "/r:System.dll",
    "/r:System.Drawing.dll",
    "/r:System.Windows.Forms.dll",
    "/r:System.Web.Extensions.dll",
    "/out:$ExePath"
)
if ($UseIcon) {
    $CscArgs += "/win32icon:$IcoPath"
}
$CscArgs += $SourceCs

Write-Host " [DERLENIYOR] $CscExe -> MR4I_Motor_Tray.exe ..." -ForegroundColor Cyan
$PrevEap = $ErrorActionPreference
$ErrorActionPreference = "Continue"
$CompileOut = & $CscExe @CscArgs 2>&1
$CompileExit = $LASTEXITCODE
if ($CompileExit -ne 0 -and $UseIcon) {
    Write-Host " [NOT] Ikon kaynagi olmadan yeniden derleniyor..." -ForegroundColor Yellow
    $CscArgsNoIcon = $CscArgs | Where-Object { $_ -notlike "/win32icon:*" }
    $CompileOut = & $CscExe @CscArgsNoIcon 2>&1
    $CompileExit = $LASTEXITCODE
}
$ErrorActionPreference = $PrevEap
if ($CompileExit -ne 0) {
    Write-Host " [HATA] Derleme basarisiz:" -ForegroundColor Red
    $CompileOut | ForEach-Object { Write-Host "   $_" -ForegroundColor Red }
    exit 1
}
Write-Host " [OK] Native Windows EXE derlendi: $ExePath" -ForegroundColor Green

# 2) Yapilandirma dosyasini kaydet
$ConfigObj = @{
    Role = $Role
    RepoDir = $RsnaDir
    YazemTailscaleIp = $YazemTailscaleIp
    Port = $Port
    EnableTunnel = (-not $NoTunnel.IsPresent)
}
$ConfigObj | ConvertTo-Json -Depth 3 | Set-Content -Path $CfgPath -Encoding UTF8
Write-Host " [OK] Yapilandirma kaydedildi: $CfgPath" -ForegroundColor Green

# 3) Windows Baslangic (Task Manager -> Startup Apps) + Eski CMD kisayollarini temizle
Write-Section "2/4 - Otomatik Baslangic (Task Manager -> Baslangic Uygulamalari)"
$RunRegPath = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
Set-ItemProperty -Path $RunRegPath -Name "MR4I_AI_Motoru" -Value "`"$ExePath`" --startup"
Write-Host " [OK] Kayit Defteri Baslangic eklendi: HKCU\...\Run\MR4I_AI_Motoru" -ForegroundColor Green
Write-Host "      -> Gorev Yoneticisi (Ctrl+Shift+Esc) > Baslangic uygulamalari sekmesinde gorunur." -ForegroundColor Gray

# Eski siyah CMD penceresi acan Startup .lnk kisayollarini temizle (cakisma olmasin)
$StartupDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs\Startup"
$OldShortcuts = @(
    "MR4I_Yazem_GPU_Destek_Startup.lnk",
    "MR4I_Canli_Sunucu_Startup.lnk"
)
foreach ($OldName in $OldShortcuts) {
    $OldPath = Join-Path $StartupDir $OldName
    if (Test-Path $OldPath) {
        Remove-Item $OldPath -Force -ErrorAction SilentlyContinue
        Write-Host " [TEMIZLENDI] Eski CMD Startup kisayolu kaldirildi: $OldName" -ForegroundColor Gray
    }
}

# 4) Masaustu ve Baslat Menusu kisayollari
Write-Section "3/4 - Masaustu & Baslat Menusu Kisayollari"
$Wsh = New-Object -ComObject WScript.Shell
$DesktopDir = [Environment]::GetFolderPath("Desktop")
$StartMenuDir = Join-Path $env:APPDATA "Microsoft\Windows\Start Menu\Programs"

$DeskLnk = Join-Path $DesktopDir "MR4I AI Motoru (Sistem Tepsisi).lnk"
$Sc1 = $Wsh.CreateShortcut($DeskLnk)
$Sc1.TargetPath = $ExePath
$Sc1.WorkingDirectory = $RsnaDir
$Sc1.Description = "MR4I AI & RTX GPU Motoru — Sistem Tepsisi Kontrol Paneli"
if ($UseIcon) { $Sc1.IconLocation = $IcoPath }
$Sc1.Save()

$MenuLnk = Join-Path $StartMenuDir "MR4I AI Motoru.lnk"
$Sc2 = $Wsh.CreateShortcut($MenuLnk)
$Sc2.TargetPath = $ExePath
$Sc2.WorkingDirectory = $RsnaDir
$Sc2.Description = "MR4I AI & RTX GPU Motoru — Sistem Tepsisi Kontrol Paneli"
if ($UseIcon) { $Sc2.IconLocation = $IcoPath }
$Sc2.Save()
Write-Host " [OK] Masaustu kisayolu hazir: $DeskLnk" -ForegroundColor Green

# 5) Simdi baslat ve dogrula
Write-Section "4/4 - Sistem Tepsisi Motorunu Baslat & Canli Dogrula"
if (-not $NoLaunch) {
    $LaunchArgs = if ($ShowWindowOnLaunch) { "" } else { "--startup" }
    if ($LaunchArgs) {
        Start-Process -FilePath $ExePath -ArgumentList $LaunchArgs -WorkingDirectory $RsnaDir
    } else {
        Start-Process -FilePath $ExePath -WorkingDirectory $RsnaDir
    }
    Write-Host " [BASLATILDI] MR4I_Motor_Tray.exe sistem tepsisinde (sag alt saat yani) calisiyor." -ForegroundColor Green
    Write-Host " [BEKLENIYOR] FastAPI + PyTorch saglik kontrolu (6 sn)..." -ForegroundColor Gray
    Start-Sleep -Seconds 6

    $CheckUrl = "http://127.0.0.1:$Port/health"
    try {
        $Health = Invoke-RestMethod -Uri $CheckUrl -TimeoutSec 5
        if ($IsYazem) {
            Write-Host " [CANLI] YAZEM RTX GPU: $($Health.gpu_name) ($($Health.gpu_vram_gb) GB VRAM) | Cihaz: $($Health.device)" -ForegroundColor Green
        } else {
            $RemoteInfo = ""
            if ($Health.remote_gpu_worker -and $Health.remote_gpu_worker.online) {
                $RemoteInfo = " | YAZEM RTX Offload: AKTIF ($($Health.remote_gpu_worker.gpu_name))"
            } else {
                $RemoteInfo = " | Mod: Yerel CPU (YAZEM acilinca otomatik RTX'e gecer)"
            }
            Write-Host " [CANLI] Nitro 5 Motoru HAZIR$RemoteInfo" -ForegroundColor Green
        }
    } catch {
        Write-Host " [NOT] Motor arka planda baslamaya devam ediyor; sistem tepsisindeki simgeye cift tiklayip canli logu gorebilirsiniz." -ForegroundColor Yellow
    }
}

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host " KURULUM TAMAMLANDI! ($Role)" -ForegroundColor Green
Write-Host " - Sistem Tepsisi  : Sag alt saat yaninda MR4I simgesi (cift tik = canli log)" -ForegroundColor White
Write-Host " - Gorev Yoneticisi: Islemler & Baslangic Uygulamalari -> MR4I AI & RTX GPU Motoru" -ForegroundColor White
Write-Host " - Otomatik Acilis : Windows acildiginda siyah CMD olmadan sessizce baslar" -ForegroundColor White
Write-Host " - Log Dosyasi     : $LogsDir\mr4i_motor.log" -ForegroundColor White
Write-Host "========================================================================" -ForegroundColor Green
