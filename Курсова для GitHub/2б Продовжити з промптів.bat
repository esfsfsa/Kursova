@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set USE_HUB_KERNELS=NO
set "VENV=%USERPROFILE%\kursova-nlp\venv"
if not exist "%VENV%\Scripts\python.exe" (echo Run file 1 first & pause & exit /b 1)
"%VENV%\Scripts\python" -c "import importlib.metadata as m,sys;sys.exit(m.version('llama-cpp-python')!='0.3.19')" || "%VENV%\Scripts\python" -m pip install --force-reinstall --no-deps https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.19/llama_cpp_python-0.3.19-cp312-cp312-win_amd64.whl || (echo INSTALL FAILED & pause & exit /b 1)
"%VENV%\Scripts\python" src\step3_prompt_baseline.py || (echo STEP 3 FAILED & pause & exit /b 1)
"%VENV%\Scripts\python" src\step4_compare.py || (echo STEP 4 FAILED & pause & exit /b 1)
"%VENV%\Scripts\python" src\step5_build_note.py || (echo STEP 5 FAILED & pause & exit /b 1)
echo DONE
pause
