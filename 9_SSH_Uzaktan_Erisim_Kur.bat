@echo off
chcp 65001 >nul
title SUBU YAZEM PC - Uzaktan SSH Erisim Kurulumu (Yonetici Gerekir)
echo ============================================================================
echo  SUBU YAZEM PC - OPENSSH SERVER + TAILSCALE / CLOUDFLARE SSH KURULUMU
echo  Not: Bu dosyaya sag tiklayip "Yonetici olarak calistir" secin.
echo ============================================================================
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp09_SSH_Uzaktan_Erisim_Kur.ps1" %*
echo.
pause
