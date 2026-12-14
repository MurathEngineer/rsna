@echo off
chcp 65001 >nul
title W13 RSNA - Windows Baslangica (Startup) Ekle
set "MR4I_TARGET=%~dp05_Canli_Sunucu_ve_Tunnel_Baslat.bat"
set "MR4I_WORKDIR=%~dp0"
set "MR4I_LNK=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\MR4I_Canli_Sunucu_Startup.lnk"

echo ============================================================================
echo  MR4I CANLI AI SUNUCU + TUNNEL -> WINDOWS BASLANGICA EKLENIYOR
echo  Hedef  : %MR4I_TARGET%
echo  Kisayol: %MR4I_LNK%
echo ============================================================================
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut($env:MR4I_LNK); $s.TargetPath = 'cmd.exe'; $s.Arguments = '/c \"\"' + $env:MR4I_TARGET + '\" startup\"'; $s.WorkingDirectory = $env:MR4I_WORKDIR; $s.WindowStyle = 7; $s.Description = 'MR4I Expert Canli PyTorch AI + Cloudflare Tunnel'; $s.Save()"

if errorlevel 1 (
    echo [HATA] Baslangic kisayolu olusturulamadi!
    pause
    exit /b 1
)

echo.
echo [OK] Windows Startup kisayolu olusturuldu!
echo      Bilgisayar acildiginda kucultulmus olarak baslar; internet yoksa bekler,
echo      internet geldiginde otomatik baglanir.
echo.
pause
