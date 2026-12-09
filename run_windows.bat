@echo off
title PSX Sentinel
cd /d "%~dp0"
echo.
echo [1/3] Installing requirements...
python -m pip install -q -r requirements.txt
if errorlevel 1 (
  echo Could not install the requirements. Is Python 3.11 or newer installed and on PATH?
  pause
  exit /b 1
)
echo.
echo [2/3] Fetching the last PSX trading session (a few minutes the first time)...
python fetch_live_data.py
if errorlevel 1 echo Could not fetch PSX data now. The app will open with the last saved data, if any.
echo.
echo [3/3] Starting PSX Sentinel. Your browser will open at http://localhost:8501
echo Keep this window open while you use the app. Close it to stop.
start "" cmd /c "timeout /t 5 >nul & start http://localhost:8501"
python -m streamlit run app.py
pause
