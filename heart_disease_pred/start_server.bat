@echo off
title Heart Disease Prediction
echo Starting server at http://localhost:5000
echo Press Ctrl+C to stop.
cd /d "%~dp0"
python app.py
pause
