@echo off
echo === GeoFin v3.0: Installing ReportLab & Running 20 Unit Tests ===
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -m pip install -q "reportlab>=4.0.0"
    ".venv\Scripts\python.exe" -m unittest discover -s tests -v
) else (
    python -m pip install -q "reportlab>=4.0.0"
    python -m unittest discover -s tests -v
)
echo.
echo Done! Close this window manually after checking the OK line above.
cmd /k
