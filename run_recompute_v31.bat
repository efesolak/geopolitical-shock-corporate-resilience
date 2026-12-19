@echo off
echo === GeoFin Resilience Engine v3.1 Final: Recompute and 30 Tests ===
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_all.py --recompute
    ".venv\Scripts\python.exe" -m unittest discover -s tests -v
) else (
    python run_all.py --recompute
    python -m unittest discover -s tests -v
)
echo.
echo Done! Close this window manually after verifying OK above.
cmd /k
