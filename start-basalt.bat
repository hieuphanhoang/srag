@echo off
REM Start the Basalt server that reranks search results, next to the
REM embedding model on one GPU.
REM
REM The order matters: the embedding model has to be in GPU memory before
REM Basalt starts. Basalt takes the memory that is left; started first, it
REM leaves too little and answers with "RAM low" errors.
REM
REM Usage: start-basalt.bat [path to Basalt's own start script]
REM The path can also come from the SRAG_BASALT_START environment variable.
setlocal
cd /d "%~dp0"

set "BASALT_START=%~1"
if "%BASALT_START%"=="" set "BASALT_START=%SRAG_BASALT_START%"
if "%BASALT_START%"=="" set "BASALT_START=..\..\Basalt\start-basalt.cmd"
if not exist "%BASALT_START%" (
    echo Basalt start script not found: %BASALT_START%
    echo Usage: start-basalt.bat [path to Basalt's own start script]
    exit /b 1
)

echo Loading the embedding model...
uv run python -c "from core.embedding import get_embedder; get_embedder().embed('warm up')"
if errorlevel 1 (
    echo The embedding model did not load. Is Ollama running?
    exit /b 1
)

call "%BASALT_START%"
