# Mocca Voice Server

Servidor local de síntesis y clonación de voz basado en **Qwen3-TTS** (Apache 2.0), diseñado con **Arquitectura Hexagonal (Ports & Adapters)**.

Nació como el servidor de voz de **[Mocca](https://moccalab.cl/)**, un asistente de chat con avatar, y funciona con cualquier cliente que hable la API de audio de OpenAI.

[![Portada de Mocca, el asistente de chat con avatar 3D](docs/mocca.jpg)](https://moccalab.cl/)

![Estudio de voz: guía de tres pasos, parámetros de la voz y prueba rápida](docs/estudio.jpg)

Expone en un único proceso y puerto (`http://localhost:8880`):
1. **API compatible con OpenAI (`POST /v1/audio/speech`)** lista para conectar con **Mocca** u otros clientes compatibles (soporte CORS, *Private Network Access* desde orígenes `https://` y ajuste de velocidad **WSOLA** sin alterar la altura tonal).
2. **Estudio Visual en Gradio (`/ui`)** estilizado con el sistema **Claymorphism** de Mocca, con botón para alternar entre claro y oscuro, auto-guardado en vivo, etiquetas flotantes de ayuda al pasar el cursor (`?`) y auto-detección de hardware.

---

## Requisitos

- **Python 3.10 o superior.** Los scripts de arranque crean el `.venv` e instalan las dependencias.
- **GPU NVIDIA (recomendada)** para el modo real. Sin GPU funciona en CPU, bastante más lento.
- **Conexión a internet la primera vez**, para descargar PyTorch y los pesos del modelo.
- El modo `--fake` no necesita GPU ni descarga de modelos.

---

## Auto-detección de Hardware

En modo **Automático** (activo por defecto), el servidor inspecciona al arrancar los recursos físicos del equipo y aplica la estrategia óptima sin editar archivos de configuración:

| Hardware detectado | Configuración aplicada automáticamente |
| :--- | :--- |
| **GPU NVIDIA >= 12 GB VRAM** *(Compute >= 8.0)* | `Qwen3-TTS-12Hz-1.7B-Base` · `bfloat16` · `CUDA Graphs` |
| **GPU NVIDIA >= 12 GB VRAM** *(Compute < 8.0)* | `Qwen3-TTS-12Hz-1.7B-Base` · `float16` · `CUDA Graphs` |
| **GPU NVIDIA 4 a < 12 GB VRAM** | `Qwen3-TTS-12Hz-0.6B-Base` · `bfloat16` / `float16` · `CUDA Graphs` |
| **Apple Silicon (`mps`)** | `Qwen3-TTS-12Hz-0.6B-Base` · `float16` · `mps` |
| **Equipo sin GPU dedicada (< 4 GB VRAM o solo CPU)** | `Qwen3-TTS-12Hz-0.6B-Base` · `float32` · `cpu` |

Desde la pestaña **Sistema** en `/ui` también se puede cambiar a modo **Manual** para elegir directamente otro checkpoint, precisión o dispositivo.

---

## Arranque rápido (usa siempre `.venv` aislado)

### En Git Bash (`MINGW64`), Linux o macOS

```bash
# Modo real con aceleración por hardware (instala dependencias en .venv la primera vez)
./start.sh

# Modo prueba instantánea sin descargar PyTorch ni pesos del modelo:
./start.sh --fake
```

### En Windows PowerShell

```powershell
.\start.ps1
# Modo prueba instantánea:
.\start.ps1 -Fake
```

Una vez iniciado:
1. Abre **`http://localhost:8880/ui`**.
2. En la pestaña **Voces**, sube un archivo o graba de **5 a 12 segundos** limpios, añade su transcripción y un identificador, y pulsa **Registrar voz**.
3. En **Estudio**, selecciona la voz (los ajustes se sincronizan automáticamente con `/v1/audio/speech`) y pulsa **Sintetizar prueba**.
4. En **Mocca** (**Ajustes -> Voz -> Servidor local**):
   - **Dirección del servidor:** `http://localhost:8880/v1`
   - **Modelo:** `qwen3-tts`
   - **Voz:** el identificador registrado

---

![Pestaña Voces: registro de una voz en tres campos](docs/voces.jpg)

Más detalle sobre las muestras de audio en [voices.example/README.md](voices.example/README.md).

---

## Privacidad y uso responsable

- Las carpetas `voices/` (muestras de audio y transcripciones) y `data/` (`runtime_settings.json`) están excluidas en `.gitignore` para impedir que grabaciones personales o datos biométricos de voz se suban por error a un repositorio público.
- Clona únicamente tu propia voz o voces de personas que hayan otorgado consentimiento explícito.

---

## Estructura Hexagonal

```text
src/voice_server/
├── domain/                 # Núcleo puro (stdlib): modelos, reglas de hardware, errores y Puertos
├── application/            # Casos de uso + asyncio.Lock compartido de GPU
├── adapters/
│   ├── inbound/
│   │   ├── http/           # FastAPI OpenAI-compatible (/v1/audio/speech, CORS + PNA)
│   │   └── ui/             # Estudio Gradio Claymorphism con tooltips flotantes
│   └── outbound/
│       ├── system/         # SystemHardwareProbe (inspección real de CUDA / MPS / CPU y RAM)
│       ├── tts/            # QwenTtsAdapter (CUDA Graphs + caché acústica) y FakeTtsAdapter
│       ├── audio/          # SoundFileWavCodec + Time-Stretch WSOLA
│       └── storage/        # FileSystemVoiceRepository y JsonSettingsRepository
└── main.py                 # Composition Root
```

## Ejecutar tests (sin GPU)

Instala primero las dependencias de desarrollo. En Windows:

```powershell
.venv\Scripts\python.exe -m pip install -e ".[dev]"
.venv\Scripts\python.exe -m pytest -v
```

En Linux o macOS:

```bash
.venv/bin/python -m pip install -e ".[dev]"
.venv/bin/python -m pytest -v
```

## Licencia

Distribuido bajo licencia [Apache 2.0](LICENSE).
