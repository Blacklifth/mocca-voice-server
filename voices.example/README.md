# Cómo preparar tus muestras de voz (`voices/`)

La carpeta `voices/` en la raíz del proyecto está **ignorada en `.gitignore`** para que tus muestras reales de voz nunca se suban por accidente a GitHub.

## Opción 1: Desde el Estudio Visual (Gradio) — Recomendado
1. Inicia el servidor (`.\start.ps1` en Windows, `./start.sh` en Linux o macOS) y abre `http://localhost:8880/ui`.
2. Ve a la pestaña **Voces**.
3. Graba de **5 a 12 segundos** con tu micrófono o sube un archivo `.wav`.
4. Escribe la **transcripción exacta** de lo que se dice en el audio y el identificador (ej. `mocca_seiyuu`).
5. Pulsa **Registrar voz**.

## Opción 2: Manualmente en la carpeta `voices/`
Coloca dos archivos con el mismo nombre base dentro de `voices/`:

```text
voices/
├── mocca_seiyuu.wav
└── mocca_seiyuu.txt
```

- `mocca_seiyuu.wav`: Audio limpio de **5 a 12 segundos** (WAV mono, 24 kHz o 44.1 kHz, sin música de fondo ni filtros agresivos de reducción de ruido como Krisp/Discord).
- `mocca_seiyuu.txt`: Texto UTF-8 con la **transcripción literal** (incluyendo signos de interrogación, exclamación y comas) de lo que se pronuncia en el `.wav`.

## Consejos para lograr calidad *Seiyuu* / VTuber
- **Actúa la muestra:** `Qwen3-TTS` clona no solo el timbre, sino también la energía, respiración y cadencia del audio de referencia. Si grabas con expresividad anime/*seiyuu*, el modelo mantendrá esa viveza.
- **Duración ideal:** Entre **5 y 12 segundos** claros. Audios de más de 20 segundos consumen más VRAM sin mejorar el timbre.
- **Uso ético:** Clona únicamente tu propia voz o voces de personas que te hayan dado su consentimiento explícito.
