@echo off
chcp 65001 >nul
rem W14 klasorunu kisa W: harfine baglar (uzun yol sorunu icin). Bu dosya W13 antigravity\scripts icindedir.
subst W: /D >nul 2>&1
subst W: "%~dp0..\..\W14"
if errorlevel 1 (
    echo [HATA] W: surucusu baglanamadi!
) else (
    echo [OK] W: surucusu baglandi.
    dir W:\
)
pause
