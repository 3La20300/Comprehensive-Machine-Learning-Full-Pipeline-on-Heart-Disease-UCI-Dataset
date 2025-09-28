@echo off
echo ====== Heart Disease Prediction App with Ngrok ======

cd /d "%~dp0"
python deployment\deploy_with_ngrok.py

pause
