@echo off
set ROOT=<BASALT_ROOT>
set CUDA=%ROOT%\.venv\Lib\site-packages\nvidia\cu13\bin\x86_64
set PATH=%CUDA%;%ROOT%\bin;<MODELS_DIR>\bin;%PATH%
set PYTHONIOENCODING=utf-8
set PYTHONUTF8=1
cd /d %ROOT%
bin\basalt.exe serve --config <MODELS_DIR>\config-router.json --python %ROOT%\.venv\Scripts\python.exe >> <MODELS_DIR>\serve.log 2>&1
