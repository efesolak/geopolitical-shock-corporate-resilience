@echo off
echo ============================================================
echo   GeoFin Resilience Engine v2.1 - Fast 60-Second Upgrade
echo ============================================================
echo.
call .venv\Scripts\activate.bat
python repair_fast_v21.py
echo.
echo Launching updated C-Suite Streamlit Simulator...
streamlit run app\streamlit_app.py
pause
