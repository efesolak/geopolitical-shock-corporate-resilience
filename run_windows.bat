@echo off
echo ============================================================
echo   GeoFin Resilience Engine v2.0 - Windows Launcher
echo ============================================================
echo.
if not exist .venv (
    echo [1/5] Creating Python virtual environment...
    python -m venv .venv
)
call .venv\Scripts\activate.bat
echo [2/5] Installing required packages...
pip install -r requirements.txt
echo.
echo [3/5] Running automated unit tests (parser, event study, econometrics)...
python -m unittest discover -s tests -v
if errorlevel 1 (
    echo Unit tests failed! Aborting.
    pause
    exit /b 1
)
echo.
echo [4/5] Running FULL LIVE pipeline (2016-2026 Real Market, BIST & SEC EDGAR Data)...
python run_all.py --live
echo.
echo [5/5] Launching Interactive C-Suite Streamlit Simulator...
streamlit run app\streamlit_app.py
pause
