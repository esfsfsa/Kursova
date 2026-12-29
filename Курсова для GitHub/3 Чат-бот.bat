@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set USE_HUB_KERNELS=NO
set "VENV=%USERPROFILE%\kursova-nlp\venv"
if not exist "%VENV%\Scripts\python.exe" (echo Run file 1 first & pause & exit /b 1)
"%VENV%\Scripts\python" src\chatbot.py
pause
