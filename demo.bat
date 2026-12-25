@echo off
rem The live demo: opens a page in the browser, drop a picture there. Nothing leaves this computer.
"%~dp0.work\venv\Scripts\python.exe" "%~dp0Code\demo\server.py" %* || goto failed
exit /b 0
:failed
echo The program stopped before it was done. If no reason stands above, the memory was full: close other programs and try again.
pause
exit /b 1
