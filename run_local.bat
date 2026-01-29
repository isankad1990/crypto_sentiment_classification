@REM @echo off
@REM echo Activating venv and running training + API + dashboard (Windows).
@REM echo 1) Activate venv: .venv\Scripts\activate
@REM echo 2) Train: python -m src.pipeline train
@REM echo 3) Score: python -m src.pipeline score
@REM echo 4) API:   uvicorn src.api:app --reload --host 127.0.0.1 --port 8000
@REM echo 5) UI:    streamlit run app/dashboard.py

@echo off
setlocal

REM ---- Go to the folder where this .bat is located (project root) ----
cd /d "%~dp0"

REM ---- (Optional) Activate venv if you have one ----
REM call ".venv\Scripts\activate.bat"

REM ---- Start MLflow UI in a new window ----
start "MLflow UI" cmd /k mlflow ui --backend-store-uri sqlite:///mlflow.db --default-artifact-root "%cd%\mlruns"

REM ---- Sleep 5 seconds ----
timeout /t 5 /nobreak >nul

REM ---- Start FastAPI (uvicorn) in a new window ----
start "FastAPI API" cmd /k uvicorn src.api:app --reload --host 127.0.0.1 --port 8000

REM ---- Sleep 5 seconds ----
timeout /t 5 /nobreak >nul

REM ---- Start Streamlit dashboard in a new window ----
start "Streamlit Dashboard" cmd /k streamlit run app/dashboard.py

REM ---- Sleep 5 seconds (optional, helps ensure services are up) ----
timeout /t 5 /nobreak >nul

REM ---- Open URLs in default browser ----
start "" "http://127.0.0.1:5000/"
start "" "http://127.0.0.1:8000/docs"

echo Started MLflow, FastAPI, and Streamlit in separate windows.
echo Opened:
echo   http://127.0.0.1:5000/
echo   http://127.0.0.1:8000/docs

endlocal