@echo off
cd /d "%~dp0"
echo Starting Arundhati Hospital OPD Triage Assistant (Offline)...
python -m streamlit run FULL_CODEpp.py --browser.gatherUsageStats false
pause
