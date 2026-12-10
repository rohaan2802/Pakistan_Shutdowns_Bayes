@echo off
setlocal EnableExtensions
chcp 65001 >nul
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
set "PYTHONHASHSEED=0"
set "MPLBACKEND=Agg"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "ROOT=%~dp0"
cd /d "%ROOT%"
set "VENV=%ROOT%.venv"
set "VPY=%VENV%\Scripts\python.exe"
set "OKFILE=%VENV%\.setup_ok"
set "PATH=%VENV%\Scripts;%PATH%"
set "PYURL=https://www.python.org/ftp/python/3.12.10/python-3.12.10-amd64.exe"
set "ARG=%~1"
set "AUTO="
if defined ARG set "AUTO=1"

title Pakistan Internet Shutdowns - Bayesian project

rem ------------------------------------------------------------------
rem  Startup: make sure the environment exists (skipped when it does)
rem ------------------------------------------------------------------
call :ensure_env
if errorlevel 1 (
    echo.
    echo [WARNING] Environment setup failed. Option 1 still works; options 2-5 need the setup.
    echo           Fix the problem shown above and run run.bat again.
)

:menu
if not defined AUTO cls
echo.
echo  ============================================================
echo   Internet Shutdowns in Pakistan - Bayesian Counterfactuals
echo  ============================================================
echo.
echo    1. Quick demo: open key result figures + report PDF  (instant)
echo    2. Live ITS demo: fit 1 model, E2 Pakistan           (about 40 s)
echo    3. Open notebooks in Jupyter                         (about 10 s)
echo    4. Run notebook 02 fully, 36 models                  (slow, 30+ min)
echo    5. Run full pipeline, notebooks 01-05                (very slow, hours)
echo    6. Exit
echo.
if defined ARG (
    set "CH=%ARG%"
    echo  Selected: %ARG%
) else (
    set "CH="
    choice /c 123456 /n /m " Select 1-6: "
    if errorlevel 6 goto :bye
    if errorlevel 5 set "CH=5"
    if errorlevel 4 if not defined CH set "CH=4"
    if errorlevel 3 if not defined CH set "CH=3"
    if errorlevel 2 if not defined CH set "CH=2"
    if errorlevel 1 if not defined CH set "CH=1"
)
set "ARG="
if "%CH%"=="1" goto :do_1
if "%CH%"=="2" goto :do_2
if "%CH%"=="3" goto :do_3
if "%CH%"=="4" goto :do_4
if "%CH%"=="5" goto :do_5
if "%CH%"=="6" goto :bye
echo Unknown choice "%CH%".
set "LASTRC=1"
goto :after

rem ------------------------------------------------------------------
:do_1
echo.
echo Opening key result figures and the report PDF ...
set "LASTRC=0"
if defined BDA_NO_OPEN (
    echo [BDA_NO_OPEN set - not launching viewers]
    for %%F in (fig03_counterfactual_national_E1_E2.png fig07_impact_forest.png fig13_hier_province_event_effects.png fig14_hmm_state_probabilities.png) do if not exist "%ROOT%figures\%%F" set "LASTRC=1"
    if not exist "%ROOT%report\Final_Report_Internet_Shutdowns_Bayesian.pdf" set "LASTRC=1"
    goto :after
)
for %%F in (fig03_counterfactual_national_E1_E2.png fig07_impact_forest.png fig13_hier_province_event_effects.png fig14_hmm_state_probabilities.png) do (
    if exist "%ROOT%figures\%%F" ( echo   %%F & start "" "%ROOT%figures\%%F" ) else ( echo   [missing] %%F & set "LASTRC=1" )
)
if exist "%ROOT%report\Final_Report_Internet_Shutdowns_Bayesian.pdf" ( echo   Final_Report_Internet_Shutdowns_Bayesian.pdf & start "" "%ROOT%report\Final_Report_Internet_Shutdowns_Bayesian.pdf" ) else ( echo   [missing] report PDF & set "LASTRC=1" )
goto :after

rem ------------------------------------------------------------------
:do_2
call :need_env || ( set "LASTRC=1" & goto :after )
echo.
echo Live ITS demo: one Bayesian counterfactual fit (election day 8 Feb 2024, Pakistan, ping-slash24).
echo Same model and priors as notebook 02, reduced sampling. No internet needed.
call :now S0
"%VPY%" "%ROOT%demo_its.py"
set "LASTRC=%errorlevel%"
call :now S1
call :elapsed S0 S1 TOT
echo Demo finished in %TOT% s.
goto :after

rem ------------------------------------------------------------------
:do_4
call :need_env || ( set "LASTRC=1" & goto :after )
echo.
echo Full notebook 02: re-fits all 36 Bayesian models from the data in data\. SLOW: 30+ min.
echo It runs on a COPY in demo_run\ - your submitted figures, results and notebooks are not touched.
echo No internet needed. Sampling prints nothing until it is done, please wait ...
call :make_sandbox "%ROOT%demo_run" min || ( set "LASTRC=1" & goto :after )
set "WD=%ROOT%demo_run"
set "NBLIST=02"
set "NBTIMEOUT=1800"
call :now S0
call :run_in_sandbox
set "LASTRC=%errorlevel%"
call :now S1
call :elapsed S0 S1 TOT
if not "%LASTRC%"=="0" (
    echo.
    echo [FAILED] notebook 02 did not finish. Submitted files are untouched. Total %TOT% s.
    goto :after
)
echo.
echo Notebook 02 finished in %TOT% s. Comparing with the submitted results ...
"%VPY%" "%ROOT%demo_compare.py" "%WD%\results\its_impact_recovery.csv" "%ROOT%results\its_impact_recovery.csv"
if errorlevel 1 set "LASTRC=1"
echo.
echo Main figure : %WD%\figures\fig03_counterfactual_national_E1_E2.png
echo Executed nb : %WD%\notebooks\02_ITS_counterfactual_RQ1_RQ3.ipynb
if defined BDA_NO_OPEN goto :after
start "" "%WD%\figures\fig03_counterfactual_national_E1_E2.png"
goto :after

rem ------------------------------------------------------------------
:do_3
call :need_env || ( set "LASTRC=1" & goto :after )
set "WD=%ROOT%jupyter_demo"
if not exist "%WD%\notebooks\01_data_and_preprocessing.ipynb" (
    echo.
    echo Creating a safe working copy in jupyter_demo\ - you can run and edit anything there,
    echo the submitted notebooks, results and figures stay untouched ...
    call :make_sandbox "%WD%" full || ( set "LASTRC=1" & goto :after )
    robocopy "%ROOT%notebooks" "%WD%\notebooks" *.ipynb /NFL /NDL /NJH /NJS /NP >nul
    robocopy "%ROOT%results" "%WD%\results" /E /NFL /NDL /NJH /NJS /NP >nul
    robocopy "%ROOT%figures" "%WD%\figures" /E /NFL /NDL /NJH /NJS /NP >nul
)
call :set_compiler
echo.
echo Starting Jupyter. A browser tab opens - pick a notebook (kernel: Python 3 / bda-shutdowns).
echo Close this window or press Ctrl+C twice to stop Jupyter.
set "NOBROWSER="
if defined BDA_NO_OPEN set "NOBROWSER=--no-browser"
"%VPY%" -m notebook --notebook-dir="%WD%\notebooks" %NOBROWSER%
set "LASTRC=%errorlevel%"
goto :after

rem ------------------------------------------------------------------
:do_5
call :need_env || ( set "LASTRC=1" & goto :after )
echo.
echo  ************************************************************
echo   WARNING: the full pipeline (notebooks 01-05) takes
echo   hours on this PC. Not recommended during a live demo.
echo   Results are written to full_run\ - the submitted files are
echo   not touched.
echo  ************************************************************
if not defined BDA_YES (
    choice /c YN /n /m " Start the full run? [Y/N]: "
    if errorlevel 2 ( set "LASTRC=0" & goto :after )
)
call :make_sandbox "%ROOT%full_run" min || ( set "LASTRC=1" & goto :after )
set "WD=%ROOT%full_run"
set "NBLIST=01 02 03 04 05"
set "NBTIMEOUT=7200"
call :now S0
call :run_in_sandbox
set "LASTRC=%errorlevel%"
call :now S1
call :elapsed S0 S1 TOT
if not "%LASTRC%"=="0" (
    echo.
    echo [FAILED] the full run stopped early after %TOT% s. See messages above.
    goto :after
)
echo.
echo Full pipeline finished in %TOT% s. Outputs: %WD%
goto :after

rem ------------------------------------------------------------------
:after
if defined AUTO goto :bye_rc
echo.
pause
set "ARG="
goto :menu

:bye_rc
endlocal & exit /b %LASTRC%

:bye
endlocal
exit /b 0

rem ==================================================================
rem  Subroutines
rem ==================================================================

:need_env
if exist "%OKFILE%" ( call :set_compiler & exit /b 0 )
call :ensure_env
exit /b %errorlevel%

:ensure_env
if exist "%OKFILE%" (
    call :set_compiler
    exit /b 0
)
echo.
echo ============================================================
echo  Setup: existing packages are checked first, only missing ones
echo  are installed (first run needs internet once, about 5-15 min)
echo ============================================================
rem ---- 1. find Python 3.12 -------------------------------------------------
echo [1/5] Looking for Python 3.12 ...
call :find_py312
if not defined PY312 (
    echo       Not found - installing Python 3.12 for this user with winget ...
    winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements
    call :find_py312
)
if not defined PY312 (
    echo       winget failed - downloading the official python.org installer ...
    curl.exe -L --fail -o "%TEMP%\python-3.12.10-amd64.exe" "%PYURL%"
    if exist "%TEMP%\python-3.12.10-amd64.exe" start /wait "" "%TEMP%\python-3.12.10-amd64.exe" /quiet InstallAllUsers=0 PrependPath=0 Include_launcher=0 Include_test=0
    call :find_py312
)
if not defined PY312 (
    echo [ERROR] Could not find or install Python 3.12. Install it from python.org and run again.
    exit /b 1
)
echo       Using %PY312%
rem ---- 2. virtual environment ---------------------------------------------
if exist "%VPY%" (
    echo [2/5] Virtual environment .venv already exists.
) else (
    echo [2/5] Creating virtual environment .venv ...
    "%PY312%" -m venv "%VENV%"
    if errorlevel 1 ( echo [ERROR] Could not create .venv & exit /b 1 )
)
rem ---- 3. packages -----------------------------------------------------------
echo [3/5] Checking installed packages against requirements.txt ...
rem run.py compares every pinned version first and installs only what is missing.
if exist "%ROOT%run.py" (
    "%VPY%" "%ROOT%run.py" --setup-only
    if errorlevel 1 (
        echo       run.py could not finish - falling back to a direct pip install ...
        "%VPY%" -m pip install --upgrade pip
        "%VPY%" -m pip install -r "%ROOT%requirements.txt" notebook nbconvert ipykernel
        if errorlevel 1 ( echo [ERROR] pip install failed - check the internet connection and run again. & exit /b 1 )
    )
) else (
    "%VPY%" -m pip install --upgrade pip
    "%VPY%" -m pip install -r "%ROOT%requirements.txt" notebook nbconvert ipykernel
    if errorlevel 1 ( echo [ERROR] pip install failed - check the internet connection and run again. & exit /b 1 )
)
rem ---- 4. kernel -------------------------------------------------------------
echo [4/5] Registering the Jupyter kernel bda-shutdowns ...
"%VPY%" -m ipykernel install --sys-prefix --name bda-shutdowns --display-name "Python (bda-shutdowns)"
if errorlevel 1 ( echo [ERROR] kernel registration failed & exit /b 1 )
rem ---- 5. check ----------------------------------------------------------------
echo [5/5] Checking the installation ...
"%VPY%" -c "import pymc, pytensor, arviz, numpyro, jax, jupytext, nbconvert, pandas; print('       PyMC', pymc.__version__, '| PyTensor', pytensor.__version__, '| ArviZ', arviz.__version__, '| NumPyro', numpyro.__version__)"
if errorlevel 1 ( echo [ERROR] package check failed & exit /b 1 )
echo ok> "%OKFILE%"
echo.
echo Setup finished.
call :set_compiler
exit /b 0

:find_py312
set "PY312="
if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY312=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not defined PY312 if exist "%ProgramFiles%\Python312\python.exe" set "PY312=%ProgramFiles%\Python312\python.exe"
if not defined PY312 (
    for /f "usebackq delims=" %%P in (`py -3.12 -c "import sys;print(sys.executable)" 2^>nul`) do set "PY312=%%P"
)
exit /b 0

:set_compiler
rem PyTensor compiles C code for speed; it needs g++ on PATH. Without it, run in slow Python mode.
set "PYTENSOR_FLAGS="
where g++ >nul 2>&1
if not errorlevel 1 exit /b 0
if exist "C:\msys64\ucrt64\bin\g++.exe" (
    set "PATH=C:\msys64\ucrt64\bin;%PATH%"
    exit /b 0
)
echo [NOTE] No g++ compiler found - PyTensor runs in slower pure-Python mode.
set "PYTENSOR_FLAGS=cxx="
exit /b 0

:make_sandbox
rem %1 = folder to (re)create, %2 = min (code+data only) or full (also report-free copy of notebooks/py)
set "SB=%~1"
if exist "%SB%" rmdir /s /q "%SB%" 2>nul
mkdir "%SB%\notebooks\py" "%SB%\figures" "%SB%\results" "%SB%\src" "%SB%\data" >nul 2>&1
robocopy "%ROOT%src" "%SB%\src" /E /XD __pycache__ /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 exit /b 1
robocopy "%ROOT%data" "%SB%\data" /E /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 exit /b 1
robocopy "%ROOT%notebooks\py" "%SB%\notebooks\py" *.py /NFL /NDL /NJH /NJS /NP >nul
if errorlevel 8 exit /b 1
copy /y "%ROOT%run_all.sh" "%SB%\" >nul
rem run MCMC chains in-process (Windows process start-up per fit is very slow)
powershell -NoProfile -Command "(Get-Content -Raw -Encoding UTF8 '%SB%\src\models.py') -replace 'cores=min\(chains, 4\)','cores=1' | Set-Content -NoNewline -Encoding utf8 '%SB%\src\models.py'"
exit /b 0

:run_in_sandbox
for %%N in (%NBLIST%) do (
    call :run_one %%N
    if errorlevel 1 exit /b 1
)
exit /b 0

:run_one
setlocal
set "NBN=%~1"
set "NBNAME="
for %%F in ("%ROOT%notebooks\py\%NBN%_*.py") do set "NBNAME=%%~nF"
if not defined NBNAME ( echo [ERROR] notebook %NBN% not found & endlocal & exit /b 1 )
echo.
echo === Notebook %NBN%: %NBNAME%
call :now T0
pushd "%WD%\notebooks"
"%VPY%" -m jupytext --to ipynb --output "%NBNAME%.ipynb" "py\%NBNAME%.py" >nul
if errorlevel 1 ( popd & echo [ERROR] jupytext failed & endlocal & exit /b 1 )
call :set_compiler
"%VPY%" -m nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=%NBTIMEOUT% --ExecutePreprocessor.kernel_name=bda-shutdowns "%NBNAME%.ipynb"
set "RC=%errorlevel%"
popd
call :now T1
call :elapsed T0 T1 EL
if not "%RC%"=="0" ( echo [FAILED] notebook %NBN% after %EL% s& endlocal & exit /b 1 )
echo Notebook %NBN% finished in %EL% s
endlocal
exit /b 0

:now
for /f "tokens=1-3 delims=:., " %%a in ("%time: =0%") do set /a "%~1=(1%%a-100)*3600+(1%%b-100)*60+(1%%c-100)"
exit /b 0

:elapsed
set /a "%~3=(%~2-%~1+86400)%%86400"
exit /b 0
