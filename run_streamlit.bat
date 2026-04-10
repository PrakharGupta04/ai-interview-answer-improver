@echo off
cd /d "%~dp0"
if "%~1"=="" (
  set STREAMLIT_PORT=8501
) else (
  set STREAMLIT_PORT=%~1
)
echo Starting Streamlit on port %STREAMLIT_PORT% ...
call "%~dp0venv\Scripts\streamlit.exe" run "%~dp0frontend\app.py" --server.port %STREAMLIT_PORT%
pause
