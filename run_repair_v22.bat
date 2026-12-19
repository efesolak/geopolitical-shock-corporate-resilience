@echo off
echo === GeoFin Resilience Engine v2.2 Fast Upgrade ===
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" repair_fast_v22.py
) else (
    python repair_fast_v22.py
)
pause
