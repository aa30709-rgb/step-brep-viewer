@echo off
setlocal
chcp 65001 >nul
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [錯誤] 請先執行一次 run.bat 建立 .venv 虛擬環境並安裝依賴。
    pause
    exit /b 1
)

set "VENV_PY=.venv\Scripts\python.exe"

echo [1/2] 安裝 PyInstaller...
"%VENV_PY%" -m pip install pyinstaller
if errorlevel 1 (
    echo [錯誤] PyInstaller 安裝失敗。
    pause
    exit /b 1
)

echo [2/2] 打包為 Windows 獨立執行目錄 (dist\StepBRepViewer)...
"%VENV_PY%" -m PyInstaller ^
    --noconfirm ^
    --clean ^
    --windowed ^
    --name "StepBRepViewer" ^
    --collect-all OCP ^
    --collect-all vtkmodules ^
    --hidden-import vtkmodules.qt.QVTKRenderWindowInteractor ^
    --hidden-import PySide6.QtCore ^
    --hidden-import PySide6.QtGui ^
    --hidden-import PySide6.QtWidgets ^
    main.py

if errorlevel 1 (
    echo [錯誤] 打包失敗。
    pause
    exit /b 1
)

echo.
echo [完成] 獨立執行檔已輸出至: dist\StepBRepViewer\StepBRepViewer.exe
pause
endlocal
