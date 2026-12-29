@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONUTF8=1
set "VENV=%USERPROFILE%\kursova-nlp\venv"
if not exist "%VENV%\Scripts\python.exe" (py -3.12 -m venv "%VENV%" || python -m venv "%VENV%")
if not exist "%VENV%\Scripts\python.exe" (echo Python not found. Install Python 3.12 from python.org & pause & exit /b 1)
"%VENV%\Scripts\python" -m pip install --upgrade pip
rem PyTorch with CUDA for NVIDIA; if it fails, requirements.txt installs the CPU version
"%VENV%\Scripts\python" -m pip install torch --index-url https://download.pytorch.org/whl/cu128
rem Prebuilt wheel: no C++ compiler needed
rem Version 0.3.19: newer builds need AVX-512, which many laptops do not have
"%VENV%\Scripts\python" -m pip install https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.19/llama_cpp_python-0.3.19-cp312-cp312-win_amd64.whl
"%VENV%\Scripts\python" -m pip install -r requirements.txt || (echo INSTALL FAILED & pause & exit /b 1)
"%VENV%\Scripts\python" src\step1_get_base_model.py || (echo MODEL DOWNLOAD FAILED & pause & exit /b 1)
echo DONE
pause
