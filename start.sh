#!/usr/bin/env bash
# Inicia Mocca Voice Server en Git Bash (MINGW64), Linux o macOS usando siempre .venv local.
# Uso:
#   ./start.sh            -> Modo real GPU/CPU con Qwen3-TTS
#   ./start.sh --fake     -> Modo prueba instantánea sin descargar PyTorch/pesos
#   ./start.sh --port 8880

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

FAKE_MODE=0
PORT=8880

while [[ $# -gt 0 ]]; do
  case "$1" in
    --fake|-f)
      FAKE_MODE=1
      shift
      ;;
    --port|-p)
      PORT="$2"
      shift 2
      ;;
    *)
      echo "Opción desconocida: $1 (usa --fake o --port <puerto>)"
      exit 1
      ;;
  esac
done

# Detectar ruta del ejecutable Python dentro de .venv (Windows Git Bash vs Linux/macOS)
if [[ -f ".venv/Scripts/python.exe" ]]; then
  VENV_PY=".venv/Scripts/python.exe"
elif [[ -f ".venv/bin/python" ]]; then
  VENV_PY=".venv/bin/python"
else
  VENV_PY=""
fi

# Crear .venv si todavía no existe
if [[ -z "$VENV_PY" ]]; then
  echo "Creando entorno virtual aislado (.venv)..."
  if command -v py >/dev/null 2>&1; then
    py -3 -m venv .venv
  elif command -v python3 >/dev/null 2>&1; then
    python3 -m venv .venv
  elif command -v python >/dev/null 2>&1; then
    python -m venv .venv
  else
    echo "Error: No se encontró Python 3.10+ instalado."
    exit 1
  fi

  if [[ -f ".venv/Scripts/python.exe" ]]; then
    VENV_PY=".venv/Scripts/python.exe"
  else
    VENV_PY=".venv/bin/python"
  fi

  "$VENV_PY" -m pip install --upgrade pip
  "$VENV_PY" -m pip install -e .
fi

# Si no es modo --fake, verificar que torch (CUDA) y faster-qwen3-tts estén dentro del .venv
if [[ "$FAKE_MODE" -eq 0 ]]; then
  if ! "$VENV_PY" -c "import torch, faster_qwen3_tts" >/dev/null 2>&1; then
    echo "Instalando PyTorch con aceleración NVIDIA CUDA (cu128) y Faster-Qwen3-TTS (CUDA Graphs) dentro de .venv..."
    "$VENV_PY" -m pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
    "$VENV_PY" -m pip install -e ".[qwen]"
  fi
  export MOCCA_TTS_ENGINE_MODE="qwen"
else
  export MOCCA_TTS_ENGINE_MODE="fake"
fi

export HF_HUB_DISABLE_SYMLINKS_WARNING="1"
export MOCCA_TTS_PORT="$PORT"

echo ""
echo "=============================================================="
echo " Mocca Voice Server iniciando (usando $VENV_PY)"
echo " -> Estudio Visual Gradio : http://localhost:${PORT}/ui"
echo " -> Endpoint para Mocca   : http://localhost:${PORT}/v1"
echo "=============================================================="
echo ""

exec "$VENV_PY" -m uvicorn voice_server.main:create_app --factory --host 127.0.0.1 --port "$PORT"
