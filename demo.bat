@echo off
rem The live demo: opens a page in the browser, drop a picture there. Nothing leaves this computer.
"%~dp0.work\venv\Scripts\python.exe" "%~dp0Code\demo\server.py" %*
if errorlevel 1 pause
