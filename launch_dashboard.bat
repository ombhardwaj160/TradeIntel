@echo off
title AI Trading Intelligence - Local Dashboard
cd /d "%~dp0"

echo ======================================================================
echo          AI TRADING INTELLIGENCE - LOCAL DASHBOARD
echo ======================================================================
echo  URL:    http://127.0.0.1:8501
echo  Mode:   Local-first, private research & paper trading
echo  Safety: ANALYSIS ONLY - Never connects to brokers or places real orders
echo ======================================================================
echo.
echo Launching browser and starting Streamlit server...
echo Press Ctrl+C in this window to stop the application.
echo.

start "" "http://127.0.0.1:8501"
".venv\Scripts\python.exe" -m streamlit run "dashboard.py" --server.port 8501 --server.address 127.0.0.1

pause
