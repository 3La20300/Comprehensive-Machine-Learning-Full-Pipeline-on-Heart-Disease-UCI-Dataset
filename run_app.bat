@echo off
echo ====== Heart Disease Prediction App ======
echo Starting the Streamlit app...

cd /d "%~dp0"
python -m streamlit run deployment\app.py

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo ERROR: Failed to start the Streamlit app.
    echo Please make sure that all requirements are installed by running:
    echo pip install -r requirements.txt
    echo.
    pause
) else (
    echo App running. Press Ctrl+C to exit.
)
