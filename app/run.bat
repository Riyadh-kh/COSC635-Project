@echo off
setlocal EnableExtensions

pushd "%~dp0.."
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

where uv >nul 2>&1
if errorlevel 1 (
    echo Installing uv ^(no administrator rights required^)...
    powershell -NoProfile -ExecutionPolicy ByPass -Command "irm https://astral.sh/uv/install.ps1 | iex"
    if errorlevel 1 (
        echo Failed to install uv. Please install it from https://docs.astral.sh/uv/ and rerun.
        pause
        popd
        exit /b 1
    )
    set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
)

if defined FACEMOE_EXTRA (
    set "EXTRA=%FACEMOE_EXTRA%"
) else (
    nvidia-smi >nul 2>&1
    if errorlevel 1 (
        set "EXTRA=cpu"
    ) else (
        set "EXTRA=cu128"
    )
)

echo Using uv environment extra: %EXTRA% ^(Windows^)
uv python install 3.12
if errorlevel 1 goto :fail

uv sync --locked --extra %EXTRA%
if errorlevel 1 goto :fail

uv run --locked --extra %EXTRA% python app/server.py %*
if errorlevel 1 goto :fail

popd
exit /b 0

:fail
echo.
echo Launch failed. See the diagnostic message above.
pause
popd
exit /b 1
