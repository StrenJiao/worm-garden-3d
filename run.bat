@echo off
rem ---------------------------------------------------------------------------
rem  Worm's Garden Adventure 3D - one click launcher for a demo machine
rem  Double click this file. It checks the packages, installs what is missing,
rem  then starts the game. Nothing else has to be prepared.
rem ---------------------------------------------------------------------------
setlocal
cd /d "%~dp0"

echo ============================================================
echo   Worm's Garden Adventure 3D
echo ============================================================

where python >nul 2>nul
if errorlevel 1 (
    echo [ERROR] Python was not found on PATH.
    echo Install Python 3.10+ from https://www.python.org/downloads/
    echo and tick "Add python.exe to PATH" during the installation.
    pause
    exit /b 1
)

python -c "import numpy, PIL, pygame" >nul 2>nul
if errorlevel 1 (
    echo [SETUP] installing numpy, pillow, pygame ...
    python -m pip install --disable-pip-version-check numpy pillow pygame
    if errorlevel 1 (
        echo [ERROR] pip could not install the packages.
        echo Check the internet connection, then run this file again.
        pause
        exit /b 1
    )
)

python -c "import numba" >nul 2>nul
if errorlevel 1 (
    echo [INFO] numba is not installed - the NumPy rasteriser will be used
    echo        and the game will lower its resolution automatically.
) else (
    echo [INFO] numba found - the fast JIT rasteriser will be used.
)

echo [RUN] starting the game ...
python worm_garden_3d.py %*

if errorlevel 1 (
    echo.
    echo [ERROR] the game stopped. Copy the text above when asking for help.
    pause
)
exit /b 0
