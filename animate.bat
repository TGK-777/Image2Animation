@echo off
rem One picture of a character in, animations out:   animate.bat picture.png
rem Choose the motions yourself:                     animate.bat picture.png --motions walk run jump wave
rem You can also drop a picture on this file. Results: out\<name of the picture>
"%~dp0.work\venv\Scripts\python.exe" "%~dp0Code\animate_character.py" --out "%~dp0out" --show %* || goto failed
exit /b 0
:failed
echo The program stopped before it was done. If no reason stands above, the memory was full: close other programs and try again.
pause
exit /b 1
