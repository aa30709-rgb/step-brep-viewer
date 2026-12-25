@echo off
setlocal enabledelayedexpansion
chcp 65001 >nul

cd /d "%~dp0"

echo ============================================================
echo   STEP 3D 模型檢視與精準 B-Rep 尺寸量測工具 (Windows 啟動)
echo ============================================================

REM 1. 優先尋找 Python 3.11
set "PY_CMD="
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.11 --version >nul 2>&1
    if !errorlevel!==0 (
        set "PY_CMD=py -3.11"
    )
)
if "%PY_CMD%"=="" (
    where python >nul 2>&1
    if %errorlevel%==0 (
        set "PY_CMD=python"
    ) else (
        echo [錯誤] 找不到 Python，請先安裝 Python 3.11 (64-bit)。
        pause
        exit /b 1
    )
)

REM 2. 建立獨立 .venv 虛擬環境
if not exist ".venv\Scripts\python.exe" (
    echo [步驟 1/4] 建立 .venv 虛擬環境...
    %PY_CMD% -m venv .venv
    if errorlevel 1 (
        echo [錯誤] 建立 .venv 失敗。
        pause
        exit /b 1
    )
)

set "VENV_PY=.venv\Scripts\python.exe"

REM 3. 安裝與驗證依賴套件
"%VENV_PY%" -c "import PySide6, OCP, vtk" >nul 2>&1
if errorlevel 1 (
    echo [步驟 2/4] 安裝 PySide6, cadquery-ocp, vtk...
    "%VENV_PY%" -m pip install --upgrade pip
    "%VENV_PY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [錯誤] 套件安裝失敗，請檢查網路與 Python 版本（建議 Python 3.11 64-bit）。
        pause
        exit /b 1
    )
)

echo [步驟 3/4] 驗證套件匯入...
"%VENV_PY%" -c "import PySide6, OCP, vtk; print('OK:', PySide6.__version__, 'VTK:', vtk.vtkVersion.GetVTKVersion())"
if errorlevel 1 (
    echo [錯誤] 套件驗證失敗。
    pause
    exit /b 1
)

REM 4. 若無範例檔則自動產生 sample_part.step
if not exist "sample_part.step" (
    echo [步驟 4/4] 自動產生範例 STEP 測試檔 sample_part.step...
    "%VENV_PY%" generate_sample.py
)

echo [啟動] 正在開啟 STEP 3D 模型檢視器...
if "%~1"=="" (
    "%VENV_PY%" main.py sample_part.step
) else (
    "%VENV_PY%" main.py "%~1"
)

endlocal
