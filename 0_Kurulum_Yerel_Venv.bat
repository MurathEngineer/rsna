@echo off
chcp 65001 >nul
title W13 RSNA - Yerel (kisa yol) venv kurulumu (Auto CUDA GPU / CPU)
set "VENV_DIR=C:\w14\rsna_w13_venv"
echo ========================================================================
echo  Yerel venv kuruluyor: %VENV_DIR%
echo  (Google Drive uzerindeki bozuk venv KULLANILMAZ)
echo ========================================================================
if not exist "C:\w14" mkdir "C:\w14"
if not exist "C:\w14\rsna_w13_artifacts" mkdir "C:\w14\rsna_w13_artifacts"
where py >nul 2>&1
if %errorlevel%==0 (set "PY=py -3") else (set "PY=python")
%PY% -m venv "%VENV_DIR%"
if errorlevel 1 (
    echo [HATA] venv olusturulamadi. Python yuklu mu?
    pause
    exit /b 1
)
"%VENV_DIR%\Scripts\python.exe" -m pip install --upgrade pip
where nvidia-smi >nul 2>&1
if %errorlevel%==0 (
    echo [GPU] NVIDIA GPU algilandi - CUDA destekli PyTorch kuruluyor...
    "%VENV_DIR%\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
)
"%VENV_DIR%\Scripts\python.exe" -m pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo [HATA] Paket kurulumu basarisiz oldu.
    pause
    exit /b 1
)
"%VENV_DIR%\Scripts\python.exe" -c "import torch; print('[CHECK] PyTorch:', torch.__version__, '| CUDA:', torch.cuda.is_available(), '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
echo.
echo [OK] Kurulum tamam: %VENV_DIR%
if /i not "%~1"=="nopause" pause
