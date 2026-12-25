<#
.SYNOPSIS
    Inicia Mocca Voice Server en Windows configurando el entorno virtual automáticamente.

.PARAMETER Fake
    Arranca con motor sintético ultraliviano sin GPU ni descarga de modelos (ideal para probar conexión con Mocca).

.PARAMETER Port
    Puerto local (por defecto 8880).
#>
param(
    [switch]$Fake,
    [int]$Port = 8880
)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

# Localizar intérprete Python (compatible con launcher 'py' de Windows o 'python' en PATH)
$PythonCmd = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    $PythonCmd = "py"
} elseif (Get-Command python -ErrorAction SilentlyContinue) {
    $PythonCmd = "python"
} else {
    Write-Error "No se encontró Python instalado. Instala Python 3.10+ desde python.org."
    exit 1
}

$VenvPython = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPython)) {
    Write-Host "Creando entorno virtual en .venv..." -ForegroundColor Cyan
    & $PythonCmd -m venv .venv
    & $VenvPython -m pip install --upgrade pip
    & $VenvPython -m pip install -e .
}

if (-not $Fake) {
    & $VenvPython -c "import torch, faster_qwen3_tts" 2>$null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Instalando PyTorch con aceleración NVIDIA CUDA (cu128) y Faster-Qwen3-TTS (CUDA Graphs)..." -ForegroundColor Cyan
        & $VenvPython -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
        & $VenvPython -m pip install -e ".[qwen]"
    }
}

$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"
$env:MOCCA_TTS_PORT = "$Port"
if ($Fake) {
    $env:MOCCA_TTS_ENGINE_MODE = "fake"
} else {
    $env:MOCCA_TTS_ENGINE_MODE = "qwen"
}

Write-Host ""
Write-Host "==============================================================" -ForegroundColor Green
Write-Host " Mocca Voice Server iniciando..." -ForegroundColor Green
Write-Host " -> Estudio Visual Gradio : http://localhost:$Port/ui" -ForegroundColor Cyan
Write-Host " -> Endpoint para Mocca   : http://localhost:$Port/v1" -ForegroundColor Cyan
Write-Host "==============================================================" -ForegroundColor Green
Write-Host ""

& $VenvPython -m uvicorn voice_server.main:create_app --factory --host 127.0.0.1 --port $Port
