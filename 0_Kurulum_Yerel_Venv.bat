@echo off
chcp 65001 >nul
title W13 RSNA - Yerel (kisa yol) venv kurulumu
set "VENV_DIR=C:\w14\rsna_w13_venv"
echo ========================================================================
echo  Yerel venv kuruluyor: %VENV_DIR%
echo  (Google Drive uzerindeki bozuk venv KULLANILMAZ)
echo ========================================================================
if not exist "C:\w14" mkdir "C:\w14"
where py >nul 2>&1
if %errorlevel%==0 (set "PY=py -3") else (set "PY=python")
%PY% -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo [HATA] venv olusturulamadi. Python yuklu mu?
    pause
    exit /b 1
)
"%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
"%VENV_DIR%\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo [HATA] Paket kurulumu basarisiz oldu.
    pause
    exit /b 1
)
echo.
echo [OK] Kurulum tamam: %VENV_DIR%
pause
