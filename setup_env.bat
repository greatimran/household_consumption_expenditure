@echo off
echo ============================================================
echo   Household Consumption Expenditure Predictor - Setup
echo ============================================================

echo.
echo [1/4] Creating virtual environment...
python -m venv venv
if errorlevel 1 (
    echo ERROR: Failed to create virtual environment.
    echo Make sure Python is installed and in PATH.
    pause
    exit /b 1
)

echo.
echo [2/4] Activating virtual environment...
call venv\Scripts\activate.bat

echo.
echo [3/4] Installing required libraries...
pip install --upgrade pip
pip install streamlit==1.40.0 pandas==2.2.3 numpy==1.26.4 scikit-learn==1.8.0 plotly==5.24.1 matplotlib==3.9.2 seaborn==0.13.2 scipy==1.14.1

if errorlevel 1 (
    echo ERROR: Failed to install libraries.
    pause
    exit /b 1
)

echo.
echo [4/4] Setup complete!
echo.
echo ============================================================
echo   To run the app, execute: run_app.bat
echo ============================================================
pause
