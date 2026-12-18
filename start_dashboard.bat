@echo off
cd /d "%~dp0"
if exist "%~dp0..\..\work\runtime\python\tools\python.exe" goto portable
if exist ".venv\Scripts\python.exe" goto check
python -m venv .venv
if errorlevel 1 exit /b 1
:check
".venv\Scripts\python.exe" -c "import streamlit, cv2, sklearn, xgboost, imageio" >nul 2>&1
if not errorlevel 1 goto run
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
:run
".venv\Scripts\python.exe" -m streamlit run app.py
exit /b
:portable
"%~dp0..\..\work\runtime\python\tools\python.exe" -m streamlit run app.py --server.address 127.0.0.1
