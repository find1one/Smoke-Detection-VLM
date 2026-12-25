@echo off
setlocal EnableExtensions
pushd "%~dp0" || exit /b 1
set "PYTHONUTF8=1"
set "PYTHONUNBUFFERED=1"
echo M2 vs M3 - OpenCV 4.10.0 - local processing only
if exist ".venv_m01\Scripts\python.exe" (
    ".venv_m01\Scripts\python.exe" -c "import cv2,numpy; assert cv2.__version__=='4.10.0' and numpy.__version__=='2.1.2'" >nul 2>&1
    if not errorlevel 1 (
        set "RUNPY=.venv_m01\Scripts\python.exe"
        goto start
    )
)
if exist ".venv_mog\Scripts\python.exe" goto deps
for %%V in (3.11 3.12 3.10) do (
    py -%%V -c "import sys; assert sys.maxsize > 2**32" >nul 2>&1
    if not errorlevel 1 (
        py -%%V -m venv .venv_mog
        if errorlevel 1 goto error
        goto deps
    )
)
python -c "import sys; assert (3,10) <= sys.version_info[:2] <= (3,12) and sys.maxsize > 2**32" >nul 2>&1
if errorlevel 1 (
    echo Please install Python 3.11 x64 with tkinter, pip and the Python Launcher, then run again.
    goto error
)
python -m venv .venv_mog
if errorlevel 1 goto error
:deps
set "RUNPY=.venv_mog\Scripts\python.exe"
"%RUNPY%" -c "import cv2,numpy; assert cv2.__version__=='4.10.0' and numpy.__version__=='2.1.2'" >nul 2>&1
if not errorlevel 1 goto start
echo Installing NumPy and OpenCV in a private virtual environment...
"%RUNPY%" -m pip install --disable-pip-version-check --only-binary=:all: -r requirements_pairs.txt
if errorlevel 1 goto error
:start
echo Choose the repository folder if asked. Then choose the original video folder.
"%RUNPY%" run_pairs.py --pair 23 %*
set "RUN_RC=%errorlevel%"
if "%RUN_RC%"=="2" goto review
if not "%RUN_RC%"=="0" goto error
echo PAIR CHECK PASS. Please return M23_return.zip from the result folder.
goto done
:review
echo REVIEW. Please return M23_return.zip if created, or a screenshot of this window.
goto done
:error
echo Failed. Please send the error text or a screenshot of this window.
set "RUN_RC=1"
:done
pause
popd
exit /b %RUN_RC%
