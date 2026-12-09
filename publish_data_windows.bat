@echo off
rem Fetch the last PSX session on this computer and push it to GitHub.
rem The online Streamlit app updates itself from GitHub. Use this if the daily GitHub workflow can't reach PSX.
cd /d "%~dp0"
python fetch_live_data.py || (pause & exit /b 1)
git add data/latest.json
git commit -m "Update PSX data"
git push
pause
