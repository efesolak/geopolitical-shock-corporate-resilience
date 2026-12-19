@echo off
echo === GeoFin Resilience Engine v4.0 Verified: Recompute and 52 Tests ===
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_all.py --recompute
    ".venv\Scripts\python.exe" -m unittest discover -s tests -v
) else (
    python run_all.py --recompute
    python -m unittest discover -s tests -v
)
echo.
echo Done! Close this window manually after checking OK above.
cmd /k
