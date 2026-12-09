@echo off
setlocal
pushd "%~dp0" || exit /b 1
powershell.exe -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0Setup-Demo.ps1" %*
set "status=%ERRORLEVEL%"
popd
if not "%status%"=="0" pause
exit /b %status%
