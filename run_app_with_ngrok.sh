#!/bin/bash

echo "====== Heart Disease Prediction App with Ngrok ======"

# Get the directory where this script is located
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

python deployment/deploy_with_ngrok.py

read -p "Press Enter to continue..."
