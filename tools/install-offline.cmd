@echo off
setlocal
cd /d "%~dp0" || exit /b 1
if not exist "wheelhouse\windows-cu128.txt" (
    echo Extract the complete Windows offline ZIP first.
    exit /b 1
)
rem Keep the local wheel path relative to support spaces in the extraction path.
set "PIP_CONFIG_FILE=nul"
set "PIP_NO_INDEX=1"
set "PIP_FIND_LINKS=wheelhouse"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
call install-windows.cmd %*
exit /b %errorlevel%
