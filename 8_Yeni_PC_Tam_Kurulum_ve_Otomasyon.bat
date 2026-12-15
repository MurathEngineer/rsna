@echo off
chcp 65001 >nul
title SUBU YAZEM / Yeni PC - Tam Kurulum ve Tum Otomasyonlar
echo ============================================================================
echo  GMM ENGINEERING / SUBU YAZEM PC - TEK TIK KURULUM + TUM OTOMASYONLAR
echo  (OtoUyandir30Dk dahil tam kurulum icin Yonetici olarak calistirabilirsiniz)
echo ============================================================================
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp08_Yeni_PC_Tam_Kurulum_ve_Otomasyon.ps1" %*
echo.
pause
