# Launcher for PneumoScan AI Clinical Dashboard
Write-Host "==========================================" -ForegroundColor Cyan
Write-Host "   Starting PneumoScan AI Dashboard...    " -ForegroundColor Green
Write-Host "==========================================" -ForegroundColor Cyan

$VENV_PYTHON = ".\.venv\Scripts\streamlit.exe"
if (-not (Test-Path $VENV_PYTHON)) {
    Write-Host "Virtual environment not found! Run pip install first." -ForegroundColor Red
    exit 1
}

& $VENV_PYTHON run app/app.py
