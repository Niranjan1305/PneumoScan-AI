@echo off
title PneumoScan AI Dashboard
echo ==========================================
echo    Starting PneumoScan AI Dashboard...
echo ==========================================
call .\.venv\Scripts\activate.bat
streamlit run app/app.py
pause
