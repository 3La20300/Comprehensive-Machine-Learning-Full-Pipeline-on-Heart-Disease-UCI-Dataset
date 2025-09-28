# This script sets up a Streamlit app with Ngrok for public access
import os
import subprocess
import time
import sys

def check_requirements():
    """Check if all required packages are installed."""
    try:
        import streamlit
        import pyngrok
        print("✅ All required packages are installed.")
        return True
    except ImportError as e:
        print(f"❌ Missing package: {e.name}")
        print("Installing required packages...")
        subprocess.run([sys.executable, "-m", "pip", "install", "streamlit", "pyngrok"])
        return False

def get_ngrok_auth_token():
    """Get the Ngrok auth token from the user if not already set."""
    from pyngrok import ngrok
    
    # Check if the token is already set
    try:
        ngrok.get_ngrok_process()
        return True
    except Exception:
        pass
    
    # Ask the user for the token
    print("
🔑 Ngrok requires an authentication token.")
    print("If you don't have one, sign up at https://ngrok.com/ and get your token.")
    token = input("Enter your Ngrok auth token: ").strip()
    
    if not token:
        print("❌ No token provided. Cannot continue.")
        return False
    
    # Set the token
    ngrok.set_auth_token(token)
    print("✅ Ngrok auth token set.")
    return True

def start_streamlit():
    """Start the Streamlit app in a separate process."""
    print("
🚀 Starting Streamlit app...")
    streamlit_process = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", "app.py"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    # Wait for Streamlit to start
    time.sleep(5)
    print("✅ Streamlit app started.")
    return streamlit_process

def start_ngrok(port=8501):
    """Start Ngrok tunnel to the Streamlit app."""
    from pyngrok import ngrok
    
    print(f"
🔗 Opening Ngrok tunnel to port {port}...")
    public_url = ngrok.connect(port)
    print(f"✅ Ngrok tunnel established!")
    print(f"
🌐 Your app is now available at:
{public_url}")
    return public_url

def main():
    """Main function to deploy Streamlit app with Ngrok."""
    print("
====== Heart Disease Prediction App Deployment ======
")
    
    # Check if requirements are met
    requirements_ok = check_requirements()
    if not requirements_ok:
        print("
Please restart this script after the packages are installed.")
        sys.exit(1)
    
    # Import now that we know the packages are installed
    from pyngrok import ngrok
    
    # Get Ngrok auth token
    token_ok = get_ngrok_auth_token()
    if not token_ok:
        sys.exit(1)
    
    # Start the Streamlit app
    streamlit_process = start_streamlit()
    
    # Start the Ngrok tunnel
    public_url = start_ngrok()
    
    print("
⚠️ Keep this terminal window open to maintain the tunnel.")
    print("Press Ctrl+C to stop the server and close the tunnel.")
    
    try:
        # Keep the script running
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("

🛑 Shutting down...")
        ngrok.kill()  # Close the tunnel
        streamlit_process.kill()  # Kill the Streamlit process
        print("✅ Server and tunnel closed.")

if __name__ == "__main__":
    main()
