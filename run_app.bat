@echo off
echo ============================================================
echo   Household Consumption Expenditure Predictor
echo   Starting Streamlit App...
echo ============================================================
echo.

if not exist "venv\Scripts\activate.bat" (
    echo Virtual environment not found!
    echo Please run setup_env.bat first.
    pause
    exit /b 1
)

call venv\Scripts\activate.bat
echo App is starting... Opening browser automatically.
echo Press Ctrl+C in this window to stop the app.
echo.
streamlit run app.py --server.port 8501 --browser.gatherUsageStats false
pause
