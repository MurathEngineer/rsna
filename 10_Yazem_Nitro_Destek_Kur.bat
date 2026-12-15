@echo off
chcp 65001 >nul
title SUBU YAZEM <-> Nitro 5 Arka Plan RTX GPU Destek Kurulumu
echo ============================================================================
echo  SUBU YAZEM (100.100.111.6) <-> NITRO 5 (100.75.116.102)
echo  Tailscale Arka Plan RTX GPU Destek Agi Kurulumu
echo  Not: YAZEM kasa uzerinde "Yonetici olarak calistir" secin.
echo ============================================================================
echo.
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp010_Yazem_Nitro_Destek_Kur.ps1" %*
echo.
pause
