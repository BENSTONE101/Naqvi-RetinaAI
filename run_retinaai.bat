@echo off
title NAQVI RetinaAI - Diabetic Retinopathy Analysis

echo ==================================================
echo   NAQVI RetinaAI - Diabetic Retinopathy Analysis
echo   URL: http://localhost:8503
echo   Press Ctrl+C or close this window to stop.
echo ==================================================
echo.

start "" /b cmd /c "timeout /t 3 /nobreak >nul && start http://localhost:8503"
if exist ".venv\Scripts\streamlit.exe" (
    .venv\Scripts\streamlit.exe run app/app.py --server.port 8503 --server.headless true
) else (
    streamlit run app/app.py --server.port 8503 --server.headless true
)

echo.
pause
