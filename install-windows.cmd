@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if /i "%~1"=="--help" (
    echo Usage: install-windows.cmd [--no-check]
    echo Installs CUDA PyTorch and Sandevistan in .venv using 64-bit Python 3.12.
    exit /b 0
)
if not "%~1"=="" if /i not "%~1"=="--no-check" exit /b 2
set "PY=.venv\Scripts\python.exe"
if exist "%PY%" goto deps
if exist ".venv" (
    echo This .venv is not a Windows environment. Extract the kit into a fresh folder.
    exit /b 1
)
py -3.12 -c "import sys" >nul 2>&1
if errorlevel 1 (
    python -c "import sys; sys.exit(sys.version_info[:2] != (3,12) or sys.maxsize < 2**32)" || goto python_error
    python -m venv .venv || exit /b 1
) else (
    py -3.12 -m venv .venv || exit /b 1
)
:deps
"%PY%" -c "import platform,sys; sys.exit(sys.version_info[:2] != (3,12) or sys.maxsize < 2**32 or platform.machine().lower() not in ('amd64','x86_64'))" || goto python_error
"%PY%" -m pip install --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128 || exit /b 1
set "PACKAGE=."
for %%F in (wheels\sandevistan-*.whl) do if exist "%%F" set "PACKAGE=%%F"
rem Different preview builds can have the same version. Refresh only our wheel.
if not "%PACKAGE%"=="." if exist ".venv\Lib\site-packages\sandevistan\__init__.py" (
    "%PY%" -m pip install --no-deps --force-reinstall "%PACKAGE%" || exit /b 1
)
"%PY%" -m pip install "triton-windows==3.6.0.post26" "%PACKAGE%[io]" || exit /b 1
"%PY%" -m pip check || exit /b 1
if /i "%~1"=="--no-check" goto ready
"%PY%" -m sandevistan.check || exit /b 1
:ready
echo Sandevistan is ready.
if exist "studio\start.cmd" echo Run studio\start.cmd to start Sandevistan Studio.
exit /b 0
:python_error
echo Install 64-bit CPython 3.12 for Windows x64. See docs\windows.md.
exit /b 1
