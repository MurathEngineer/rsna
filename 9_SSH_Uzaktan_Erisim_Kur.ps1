# ==============================================================================
# SUBU YAZEM PC - Uzaktan SSH Erisim Kurulumu (OpenSSH Server + Tailscale / Cloudflare)
# - Windows 11 OpenSSH Server (sshd) otomatik kurulum, PowerShell varsayilan kabuk
# - Administrators grubu icin dogru ACL ile authorized_keys yapilandirmasi
# - Universite NAT/Firewall arkasindan port yonlendirmesiz erisim (Tailscale + Cloudflare Tunnel)
# - Prizdeyken uyku engelleme (SSH baglantisi kopmamasi icin)
# ==============================================================================
param(
    [string]$PublicKey = "",
    [string]$TailscaleHostname = "subu-yazem",
    [string]$CloudflareSshHost = "ssh-yazem.gmmengineering.com",
    [switch]$SkipTailscale,
    [switch]$KeyOnly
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

function Refresh-ProcessPath {
    $MachinePath = [Environment]::GetEnvironmentVariable("Path", "Machine")
    $UserPath = [Environment]::GetEnvironmentVariable("Path", "User")
    $env:Path = "$MachinePath;$UserPath"
}

if (-not (Test-IsAdmin)) {
    Write-Host "[HATA] Bu betik Yonetici (Administrator) yetkisi gerektirir!" -ForegroundColor Red
    Write-Host "       PowerShell'e sag tiklayip 'Yonetici olarak calistir' secin ve tekrar deneyin." -ForegroundColor Yellow
    exit 1
}

Write-Section "SUBU YAZEM PC - UZAKTAN SSH KURULUMU BASLATILIYOR"

# 1) Windows OpenSSH Server Kurulumu
Write-Section "1/6 - Windows OpenSSH Server (sshd)"
$Cap = Get-WindowsCapability -Online | Where-Object { $_.Name -like "OpenSSH.Server*" } | Select-Object -First 1
if (-not $Cap) {
    Write-Host " [HATA] OpenSSH.Server ozelligi Windows uzerinde bulunamadi." -ForegroundColor Red
    exit 1
}
if ($Cap.State -ne "Installed") {
    Write-Host " [KURULUYOR] $($Cap.Name)..." -ForegroundColor Yellow
    Add-WindowsCapability -Online -Name $Cap.Name | Out-Null
    Write-Host " [OK] OpenSSH Server kuruldu." -ForegroundColor Green
} else {
    Write-Host " [OK] OpenSSH Server zaten kurulu." -ForegroundColor Green
}

Set-Service -Name sshd -StartupType Automatic
Start-Service -Name sshd
if (Get-Service -Name ssh-agent -ErrorAction SilentlyContinue) {
    Set-Service -Name ssh-agent -StartupType Automatic
    Start-Service -Name ssh-agent
}
Write-Host " [OK] sshd servisi aktif ve otomatik baslatmaya alindi." -ForegroundColor Green

# 2) Varsayilan SSH Kabugu = PowerShell & Guvenlik Duvari (Port 22)
Write-Section "2/6 - PowerShell Kabugu & Windows Guvenlik Duvari (TCP 22)"
$ShellPath = "C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
$Pwsh = (Get-Command pwsh -ErrorAction SilentlyContinue).Source
if ($Pwsh -and (Test-Path $Pwsh)) { $ShellPath = $Pwsh }

New-Item -Path "HKLM:\SOFTWARE\OpenSSH" -Force | Out-Null
New-ItemProperty -Path "HKLM:\SOFTWARE\OpenSSH" -Name "DefaultShell" -Value $ShellPath -PropertyType String -Force | Out-Null
Write-Host " [OK] SSH varsayilan kabugu ayarlandi: $ShellPath" -ForegroundColor Green

$FwRule = Get-NetFirewallRule -Name "OpenSSH-Server-In-TCP" -ErrorAction SilentlyContinue
if (-not $FwRule) {
    New-NetFirewallRule -Name "OpenSSH-Server-In-TCP" -DisplayName "OpenSSH Server (sshd)" -Enabled True -Direction Inbound -Protocol TCP -Action Allow -LocalPort 22 | Out-Null
    Write-Host " [OK] Firewall kurali eklendi: TCP 22 (OpenSSH-Server-In-TCP)" -ForegroundColor Green
} else {
    Enable-NetFirewallRule -Name "OpenSSH-Server-In-TCP" | Out-Null
    Write-Host " [OK] Firewall kurali aktif: OpenSSH-Server-In-TCP" -ForegroundColor Green
}

# 3) SSH Anahtar (Public Key) & Administrators ACL Yapilandirmasi
Write-Section "3/6 - SSH Anahtar (Public Key) Yapilandirmasi"
$UserSshDir = Join-Path $env:USERPROFILE ".ssh"
if (-not (Test-Path $UserSshDir)) {
    New-Item -ItemType Directory -Path $UserSshDir -Force | Out-Null
}
$UserAuthKeys = Join-Path $UserSshDir "authorized_keys"
$AdminAuthKeys = "C:\ProgramData\ssh\administrators_authorized_keys"

# Yerel istemci olarak da kullanabilmek icin Ed25519 anahtari yoksa olustur
$LocalId = Join-Path $UserSshDir "id_ed25519"
if (-not (Test-Path $LocalId)) {
    Start-Process -FilePath "ssh-keygen.exe" -ArgumentList "-t ed25519 -f `"$LocalId`" -N `"`" -C subu-yazem" -Wait -NoNewWindow
    Write-Host " [OK] Bu PC icin yeni Ed25519 anahtari olusturuldu: $LocalId.pub" -ForegroundColor Green
}

$KeysToAdd = @()
if ($PublicKey -and $PublicKey.Trim().Length -gt 20) {
    $KeysToAdd += $PublicKey.Trim()
}
$ArtifactAuthFile = "C:\w14\rsna_w13_artifacts\authorized_keys"
if (Test-Path $ArtifactAuthFile) {
    $KeysToAdd += (Get-Content $ArtifactAuthFile | Where-Object { $_.Trim() -and -not $_.Trim().StartsWith("#") })
}

if ($KeysToAdd.Count -gt 0) {
    foreach ($Key in $KeysToAdd) {
        if (-not (Test-Path $UserAuthKeys) -or -not ((Get-Content $UserAuthKeys -Raw) -like "*$Key*")) {
            Add-Content -Path $UserAuthKeys -Value $Key -Encoding ascii
        }
        if (-not (Test-Path $AdminAuthKeys) -or -not ((Get-Content $AdminAuthKeys -Raw) -like "*$Key*")) {
            Add-Content -Path $AdminAuthKeys -Value $Key -Encoding ascii
        }
    }
    # Windows OpenSSH, Administrators grubundaki kullanicilar icin bu ACL'yi zorunlu tutar
    & icacls.exe $AdminAuthKeys /inheritance:r /grant "Administrators:F" /grant "SYSTEM:F" | Out-Null
    Write-Host " [OK] Public key eklendi (kullanici + administrators_authorized_keys ACL dogrulandi)." -ForegroundColor Green
} else {
    Write-Host " [BILGI] Henuz harici -PublicKey verilmedi; mevcut Windows kullanici sifrenizle baglanabilirsiniz." -ForegroundColor Yellow
    Write-Host "         Anahtar eklemek icin daha sonra su komutu calistirabilirsiniz:" -ForegroundColor Gray
    Write-Host "         .\9_SSH_Uzaktan_Erisim_Kur.ps1 -PublicKey 'ssh-ed25519 AAAA...'" -ForegroundColor Gray
}

if ($KeyOnly) {
    $SshdCfg = "C:\ProgramData\ssh\sshd_config"
    if ((Test-Path $AdminAuthKeys) -and (Test-Path $SshdCfg)) {
        $CfgText = Get-Content $SshdCfg -Raw
        $CfgText = $CfgText -replace "(?m)^#?\s*PasswordAuthentication\s+.*$", "PasswordAuthentication no"
        $CfgText = $CfgText -replace "(?m)^#?\s*PubkeyAuthentication\s+.*$", "PubkeyAuthentication yes"
        Set-Content -Path $SshdCfg -Value $CfgText -Encoding utf8
        Restart-Service sshd
        Write-Host " [GUVENLIK] Parola girisi kapatildi; yalnizca SSH anahtari ile giris aktif." -ForegroundColor Green
    } else {
        Write-Host " [UYARI] -KeyOnly icin once en az bir -PublicKey eklenmeli (kilitlenmeyi onlemek icin atlandi)." -ForegroundColor Yellow
    }
}

# 4) Prizdeyken Uyku Engelleme (7/24 Uzaktan SSH Erisimi)
Write-Section "4/6 - Guc Ayarlari (Prizde Uyku Engelleme)"
& powercfg /change standby-timeout-ac 0 | Out-Null
& powercfg /change hibernate-timeout-ac 0 | Out-Null
Write-Host " [OK] Prizde uyku ve hazirda bekletme kapatildi (ekran kapanmaya devam eder)." -ForegroundColor Green

# 5) NAT / Universite Guvenlik Duvari Arkasindan Erisim (Tailscale + Cloudflare Tunnel Rehberi)
Write-Section "5/6 - Uzaktan Erisim Tuneli (Tailscale & Cloudflare Tunnel)"
$TailscaleIp = ""
if (-not $SkipTailscale) {
    if (-not (Get-Command tailscale -ErrorAction SilentlyContinue)) {
        if (Get-Command winget -ErrorAction SilentlyContinue) {
            Write-Host " [KURULUYOR] Tailscale (NAT/Universite agi arkasindan dogrudan SSH icin)..." -ForegroundColor Yellow
            winget install --id Tailscale.Tailscale --exact --silent --accept-package-agreements --accept-source-agreements
            Refresh-ProcessPath
        } else {
            Write-Host " [UYARI] winget yok; Tailscale'i https://tailscale.com/download adresinden kurabilirsiniz." -ForegroundColor Yellow
        }
    } else {
        Write-Host " [OK] Tailscale zaten kurulu." -ForegroundColor Green
    }

    $TsExe = (Get-Command tailscale -ErrorAction SilentlyContinue).Source
    if (-not $TsExe -and (Test-Path "C:\Program Files\Tailscale\tailscale.exe")) {
        $TsExe = "C:\Program Files\Tailscale\tailscale.exe"
    }
    if ($TsExe) {
        try {
            $TsIpOut = & $TsExe ip -4 2>$null
            if ($TsIpOut) {
                $TailscaleIp = ($TsIpOut | Select-Object -First 1).Trim()
                Write-Host " [OK] Tailscale bagli! IP: $TailscaleIp" -ForegroundColor Green
            } else {
                Write-Host " [AKSIYON] Tailscale oturum acma penceresi aciliyor (Google hesabinizla giris yapin)..." -ForegroundColor Cyan
                Start-Process -FilePath $TsExe -ArgumentList "up --hostname=$TailscaleHostname --unattended" -NoNewWindow
            }
        } catch {
            Write-Host " [BILGI] Tailscale uygulamasini baslatip Google hesabinizla giris yapin." -ForegroundColor Yellow
        }
    }
}

# 6) Dogrulama & Diger PC'ler Icin Hazir ~/.ssh/config Ciktisi
Write-Section "6/6 - Baglanti Dogrulamasi & Diger PC'ler Icin SSH Config"
$PortTest = Test-NetConnection -ComputerName 127.0.0.1 -Port 22 -WarningAction SilentlyContinue
$SshUser = $env:USERNAME
$LocalIps = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue | Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } | Select-Object -ExpandProperty IPAddress) -join ", "
$HostTarget = if ($TailscaleIp) { $TailscaleIp } else { $TailscaleHostname }

$ClientCfgPath = "C:\w14\ssh_client_config_yazem.txt"
$ClientCfg = @"
# ==============================================================================
# Diger PC'lerinizde (Acer Nitro / Lenovo / Mac / Linux) ~/.ssh/config dosyasina ekleyin
# Antigravity Desktop / VS Code -> 'Remote - SSH: Connect to Host' -> 'yazem'
# ==============================================================================

# YONTEM 1 (ONERILEN - Tailscale ile dogrudan hizli SSH & Remote-SSH):
Host yazem
    HostName $HostTarget
    User $SshUser
    Port 22
    ServerAliveInterval 30
    ServerAliveCountMax 3

# YONTEM 2 (Cloudflare Zero Trust Tunnel ile - Tunnel panelinde $CloudflareSshHost -> ssh://localhost:22 ekledikten sonra):
Host yazem-cf
    HostName $CloudflareSshHost
    User $SshUser
    ProxyCommand cloudflared access ssh --hostname %h
    ServerAliveInterval 30

# ==============================================================================
# Hizli Test Komutlari (diger PC terminalinde):
#   ssh yazem
#   ssh -L 8000:127.0.0.1:8000 yazem   # SUBU YAZEM GPU FastAPI'sini kendi PC'nizde acin
# ==============================================================================
"@

if (-not (Test-Path "C:\w14")) { New-Item -ItemType Directory -Path "C:\w14" -Force | Out-Null }
Set-Content -Path $ClientCfgPath -Value $ClientCfg -Encoding UTF8

Write-Host " [CHECK] sshd Durumu     : $((Get-Service sshd).Status)" -ForegroundColor Green
Write-Host " [CHECK] Port 22 Dinleme : $($PortTest.TcpTestSucceeded)" -ForegroundColor Green
Write-Host " [CHECK] SSH Kullanici   : $SshUser" -ForegroundColor White
Write-Host " [CHECK] Yerel IP(ler)   : $LocalIps" -ForegroundColor White
if ($TailscaleIp) {
    Write-Host " [CHECK] Tailscale IP    : $TailscaleIp (Hostname: $TailscaleHostname)" -ForegroundColor Green
}
Write-Host " [CHECK] Hazir Config    : $ClientCfgPath" -ForegroundColor Cyan
Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host " TAMAMLANDI! Diger PC'nizden baglanmak icin:" -ForegroundColor Green
Write-Host "   1) Tailscale'de ayni hesapla giris yapin -> ssh $SshUser@$HostTarget" -ForegroundColor White
Write-Host "   2) Veya Cloudflare Tunnel panelinde '$CloudflareSshHost -> ssh://localhost:22' ekleyip" -ForegroundColor White
Write-Host "      'ssh yazem-cf' ile baglanin." -ForegroundColor White
Write-Host "========================================================================" -ForegroundColor Green
