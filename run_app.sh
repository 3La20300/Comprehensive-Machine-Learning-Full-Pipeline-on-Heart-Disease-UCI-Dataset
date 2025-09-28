#!/bin/bash

echo "====== Heart Disease Prediction App ======"
echo "Starting the Streamlit app..."

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

python -m streamlit run deployment/app.py

if [ $? -ne 0 ]; then
    echo
    echo "ERROR: Failed to start the Streamlit app."
    echo "Please make sure that all requirements are installed by running:"
    echo "pip install -r requirements.txt"
    echo
    read -p "Press Enter to continue..."
else
    echo "App running. Press Ctrl+C to exit."
fi
