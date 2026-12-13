@echo off
chcp 65001 >nul
set OPENBLAS_NUM_THREADS=2
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
title W13 RSNA V61.5 - Kaggle Master Lokal Calistirici
echo ========================================================================
echo  W13 RSNA V61.5 TEK DOSYA KAGGLE MASTER CALISTIRILIYOR...
echo ========================================================================
echo.
call "%~dp0scripts\_env.bat"
if errorlevel 1 (
    pause
    exit /b 1
)
"%VENV_PY%" "%~dp0W13_RSNA_CV_Agent_Kaggle_Master.py"
echo.
pause
