@echo off
setlocal
cd /d "%~dp0.." || exit /b 1
if not defined SDV_PYTHON (
    if not exist ".venv\Scripts\python.exe" (
        echo Run install-windows.cmd from the project root first, or set SDV_PYTHON.
        exit /b 1
    )
    set "SDV_PYTHON=.venv\Scripts\python.exe"
)
if not exist "studio\dist\index.html" (
    pushd studio || exit /b 1
    call npm ci --include=dev --no-audit --no-fund || exit /b 1
    call npm run build || exit /b 1
    popd
)
"%SDV_PYTHON%" -m studio %*
exit /b %errorlevel%
