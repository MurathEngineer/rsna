@echo off
rem Ortak venv bulucu. Kullanim: call "%~dp0_env.bat"  -> VENV_PY degiskenini ayarlar.
rem Oncelik: RSNA_VENV_PY ortam degiskeni, C:\w14 (kisa yol, onerilen), D:\w14, D:\, W: (subst).
set "VENV_PY="
for %%P in ("%RSNA_VENV_PY%" "C:\w14\rsna_w13_venv\Scripts\python.exe" "D:\w14\rsna_w13_venv\Scripts\python.exe" "D:\rsna_w13_venv\Scripts\python.exe" "W:\rsna_w13_venv\Scripts\python.exe") do (
    if not defined VENV_PY if exist "%%~P" set "VENV_PY=%%~P"
)
if not defined VENV_PY (
    echo [HATA] rsna_w13_venv bulunamadi. Once 0_Kurulum_Yerel_Venv.bat dosyasini calistirin.
    exit /b 1
)
"%VENV_PY%" -c "import fastapi, uvicorn, opentelemetry.environment_variables" >nul 2>&1
if errorlevel 1 (
    echo [HATA] Bulunan venv bozuk/eksik: %VENV_PY%
    echo        Google Drive uzun yol sorunu dosyalari eksik birakmis olabilir.
    echo        Cozum: 0_Kurulum_Yerel_Venv.bat ile C:\w14\rsna_w13_venv olusturun.
    exit /b 1
)
exit /b 0
