@echo off
rem Start the visualisation panel: load the models, serve the page on 127.0.0.1.
rem Usage: run_panel.bat [port] [device]      e.g.  run_panel.bat 8765 cuda
setlocal
set "ROOT=%~dp0"
cd /d "%ROOT%" || exit /b 1

set "PORT=%~1"
if "%PORT%"=="" set "PORT=8765"
set "DEVICE=%~2"
if "%DEVICE%"=="" set "DEVICE=cuda"

set "PY=%GGMPC_PYTHON%"
if "%PY%"=="" set "PY=E:\CondaEnvData\envs\GGMPC\python.exe"
if not exist "%PY%" (
  echo [ERROR] interpreter not found: %PY%
  echo Set GGMPC_PYTHON to your python.exe and run this file again.
  pause
  exit /b 1
)
if not exist "%ROOT%scripts\panel_server.py" (
  echo [ERROR] scripts\panel_server.py is missing next to this file.
  pause
  exit /b 1
)

set "PYTHONPATH=%ROOT%src"
echo Panel:  http://127.0.0.1:%PORT%/    device=%DEVICE%
if not defined PANEL_NO_BROWSER start "" "http://127.0.0.1:%PORT%/"

"%PY%" "%ROOT%scripts\panel_server.py" --port %PORT% --device %DEVICE%
echo.
echo The panel server exited. Check the messages above.
pause
endlocal
