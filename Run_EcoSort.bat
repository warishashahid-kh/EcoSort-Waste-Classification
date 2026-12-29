@echo off
title EcoSort AI - Waste Classification
cd /d "%~dp0"

echo Starting EcoSort AI...
echo Loading trained machine learning model...

"venv312\Scripts\python.exe" -m streamlit run app.py --server.address 127.0.0.1

pause