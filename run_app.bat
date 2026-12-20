@echo off
REM ==========================================================
REM  CSE382 H2 Hotel ML - one-click launcher for the GUI
REM  1st run: creates .\venv and installs requirements.txt
REM  Then opens the Streamlit app in the browser.
REM ==========================================================
cd /d "%~dp0"
if not exist "venv\Scripts\python.exe" (
    echo Creating virtual environment with Python 3.11 ...
    py -3.11 -m venv venv || python -m venv venv
    venv\Scripts\python.exe -m pip install --upgrade pip
    venv\Scripts\python.exe -m pip install -r requirements.txt
)
venv\Scripts\python.exe -m streamlit run app\streamlit_app.py
pause
