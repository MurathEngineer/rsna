@echo off
chcp 65001 >nul
title W13 RSNA - Windows Baslangica (Sistem Tepsisi + Gorev Yoneticisi) Ekle
echo ============================================================================
echo  MR4I AI ^& RTX GPU MOTORU -> WINDOWS BASLANGICA (SISTEM TEPSISI) EKLENIYOR
echo  - Gorev Yoneticisi (Islemler + Baslangic Uygulamalari) icinde gorunur.
echo  - Siyah CMD penceresi acmadan sag alt sistem tepsisine kuculur.
echo ============================================================================
echo.
if exist "%~dp0scripts\install_tray_app.ps1" (
    powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0scripts\install_tray_app.ps1" %*
    echo.
    pause
    exit /b %errorlevel%
)

set "MR4I_TARGET=%~dp05_Canli_Sunucu_ve_Tunnel_Baslat.bat"
set "MR4I_WORKDIR=%~dp0"
set "MR4I_LNK=%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\MR4I_Canli_Sunucu_Startup.lnk"
powershell -NoProfile -ExecutionPolicy Bypass -Command "$ws = New-Object -ComObject WScript.Shell; $s = $ws.CreateShortcut($env:MR4I_LNK); $s.TargetPath = 'cmd.exe'; $s.Arguments = '/c \"\"' + $env:MR4I_TARGET + '\" startup\"'; $s.WorkingDirectory = $env:MR4I_WORKDIR; $s.WindowStyle = 7; $s.Description = 'MR4I Expert Canli PyTorch AI + Cloudflare Tunnel'; $s.Save()"
pause
