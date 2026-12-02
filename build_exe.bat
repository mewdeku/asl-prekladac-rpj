@echo off
REM Zostavi spustitelny subor dist\ASL-prekladac.exe (Windows).
REM Spustite dvojklikom alebo z prikazoveho riadku v priecinku projektu.
cd /d "%~dp0"
set PYTHONUTF8=1
if not exist .venv-build (
    python -m venv .venv-build || goto :error
)
call .venv-build\Scripts\activate.bat || goto :error
python -m pip install --upgrade pip
python -m pip install -r requirements-build.txt || goto :error
python -m pip uninstall -y opencv-python opencv-python-headless >nul 2>&1
python -m pip install --force-reinstall --no-deps opencv-contrib-python || goto :error
if not exist models\hand_landmarker.task (
    python -c "from asl_translator.landmarks import ensure_hand_model; ensure_hand_model()" || goto :error
)
pyinstaller --noconfirm --clean packaging\asl_translator.spec || goto :error
echo.
echo Hotovo: dist\ASL-prekladac.exe
pause
exit /b 0
:error
echo Zostavenie zlyhalo.
pause
exit /b 1
