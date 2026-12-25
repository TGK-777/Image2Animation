@echo off
rem Once per computer: Python packages, the published models (9.6 GB) and our trained weights (0.3 GB).
rem Needs Windows, Python 3.14 and an NVIDIA card. A download that breaks off goes on where it stopped: start this file again.
cd /d "%~dp0"
where nvidia-smi >nul 2>nul || (
  echo No NVIDIA card was found. The program needs one to draw. The finished examples in the folder Visuals open without it.
  echo Press a key to install anyway, or close this window.
  pause >nul
)
if not exist .work\venv\Scripts\python.exe python -m venv .work\venv || goto failed
.work\venv\Scripts\python.exe -m pip install -r requirements.txt || goto failed
.work\venv\Scripts\python.exe -m pip install --no-deps rtmlib==0.0.16 || goto failed
.work\venv\Scripts\python.exe Code\data\grab.py use || goto failed
.work\venv\Scripts\python.exe Code\data\weights.py get || goto failed
echo Ready. Now drop a picture on animate.bat
pause
exit /b 0
:failed
echo Something went wrong, see the lines above.
pause
exit /b 1
