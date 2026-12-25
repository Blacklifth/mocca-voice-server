"""Catálogo de etiquetas con tooltip flotante al pasar el mouse (?) y hoja de estilos Claymorphism.

Reglas de diseño aplicadas:
- Cero emojis en títulos, controles o textos de ayuda.
- El icono (?) NO es un botón: es un indicador SVG plano que despliega un label flotante
  al pasar el cursor (:hover) o enfocar con teclado (:focus-visible), sin desplazar el layout.
- Los componentes de audio (ondas/reproductor) se mantienen planos y limpios sin claymorphism.
- Todas las descripciones son universales (agnósticas al equipo del usuario).
"""

from __future__ import annotations

import html
from dataclasses import dataclass


@dataclass(frozen=True)
class ParamHelpSpec:
    title: str
    tech_name: str
    what_it_does: str
    exact_config: str
    what_to_expect: str


PARAM_HELP: dict[str, ParamHelpSpec] = {
    "default_voice": ParamHelpSpec(
        title="Perfil de voz",
        tech_name="default_voice",
        what_it_does=(
            "Define qué voz clonada de la carpeta 'voices/' responderá por defecto cuando un cliente "
            "conectado a '/v1/audio/speech' solicite síntesis de audio."
        ),
        exact_config=(
            "Selecciona el par '<id>.wav' + '<id>.txt' activo y mantiene su huella acústica en caché."
        ),
        what_to_expect=(
            "Al elegir otra voz aquí se guarda al instante y las siguientes frases generadas por Mocca "
            "u otros clientes usarán esa nueva identidad vocal."
        ),
    ),
    "fallback_to_default_voice": ParamHelpSpec(
        title="Respaldo automático de voz",
        tech_name="fallback_to_default_voice",
        what_it_does=(
            "Evita errores 404 cuando una aplicación externa envía un identificador de voz genérico "
            "(como 'alloy' de OpenAI o 'ef_dora' de Kokoro) que no existe en tu carpeta local."
        ),
        exact_config=(
            "Cuando es True y el campo 'voice' del request no coincide con ningún archivo en 'voices/', "
            "redirige automáticamente la petición al perfil de voz activo."
        ),
        what_to_expect=(
            "Activado: conexión inmediata sin configurar nombres exactos en el cliente. "
            "Desactivado: validación estricta; devuelve HTTP 404 si el ID solicitado no existe."
        ),
    ),
    "default_language": ParamHelpSpec(
        title="Idioma",
        tech_name="language",
        what_it_does=(
            "Indica las reglas fonéticas y de acentuación con las que debe pronunciarse el texto nuevo, "
            "sin importar en qué idioma fue grabada la muestra original."
        ),
        exact_config=(
            "Configura el parámetro 'language' en 'Qwen3TTSModel.generate_voice_clone' y normaliza "
            "códigos cortos como 'es' o 'e'."
        ),
        what_to_expect=(
            "Fijar 'Español' asegura vocales y cadencia estables en español incluso en respuestas muy cortas. "
            "'Automático' detecta el idioma por frase, útil si el texto alterna varios idiomas."
        ),
    ),
    "base_speed": ParamHelpSpec(
        title="Ritmo base",
        tech_name="base_speed",
        what_it_does=(
            "Ajusta la velocidad de locución conservando intacta la altura tonal (pitch) original de la voz."
        ),
        exact_config=(
            "Multiplica el parámetro 'speed' enviado por el cliente y aplica estiramiento temporal WSOLA "
            "(ventanas Hann de 25 ms con correlación cruzada)."
        ),
        what_to_expect=(
            "En 1,00x mantiene la cadencia natural clonada. Entre 1,05x y 1,18x suena más ágil sin agudizar "
            "el timbre; valores extremos (< 0,78x o > 1,32x) hacen perceptible el ajuste temporal."
        ),
    ),
    "x_vector_only_mode": ParamHelpSpec(
        title="Modo de clonación",
        tech_name="x_vector_only_mode",
        what_it_does=(
            "Determina si el modelo condiciona la generación con el audio completo más su transcripción "
            "o si extrae únicamente el vector de timbre del hablante."
        ),
        exact_config=(
            "Controla el flag booleano 'x_vector_only_mode' al construir el prompt acústico de referencia."
        ),
        what_to_expect=(
            "Contexto completo (ICL): mayor fidelidad en respiración, expresividad y prosodia cuando la muestra "
            "fue grabada en silencio. Solo timbre (x-vector): ignora ruidos o música de fondo en muestras extraídas de medios."
        ),
    ),
    "temperature": ParamHelpSpec(
        title="Temperatura",
        tech_name="temperature",
        what_it_does=(
            "Regula el grado de variación entonativa y expresividad emocional en cada frase generada."
        ),
        exact_config=(
            "Escala la distribución de probabilidad de logits en el muestreo autorregresivo (0,10 a 1,50)."
        ),
        what_to_expect=(
            "Valores altos (0,85 – 1,05) producen inflexiones más vivas y actuadas; valores moderados "
            "(0,65 – 0,78) dan una lectura más estable, predecible y con cortes de frase más limpios."
        ),
    ),
    "top_p": ParamHelpSpec(
        title="Top-P",
        tech_name="top_p",
        what_it_does=(
            "Descarta la cola de tokens acústicos menos probables conservando solo el núcleo cuya probabilidad suma P."
        ),
        exact_config=(
            "Configura el umbral de 'nucleus sampling' ('top_p', de 0,10 a 1,00) del decodificador."
        ),
        what_to_expect=(
            "Entre 0,90 y 0,96 conserva naturalidad eliminando artefactos ocasionales. Bajarlo de 0,75 "
            "reduce matices y vuelve la entonación más uniforme."
        ),
    ),
    "top_k": ParamHelpSpec(
        title="Top-K",
        tech_name="top_k",
        what_it_does=(
            "Restringe cada paso de predicción acústica a los K candidatos más probables."
        ),
        exact_config=(
            "Configura 'top_k' (1 a 100) en la etapa de muestreo del modelo generativo."
        ),
        what_to_expect=(
            "Entre 40 y 60 ofrece el mejor balance entre riqueza vocal y estabilidad. Valores muy bajos (< 15) "
            "pueden sonar rígidos; valores cercanos a 100 admiten más variación."
        ),
    ),
    "repetition_penalty": ParamHelpSpec(
        title="Antirrepetición",
        tech_name="repetition_penalty",
        what_it_does=(
            "Penaliza tokens acústicos emitidos recientemente para evitar bucles, tartamudeos o silencios prolongados."
        ),
        exact_config=(
            "Configura 'repetition_penalty' (1,00 a 1,50) sobre la secuencia de códigos generados."
        ),
        what_to_expect=(
            "Alrededor de 1,05 previene repeticiones al final de oraciones largas sin alterar la dicción. "
            "Subirlo por encima de 1,20 puede acortar vocales sostenidas naturales."
        ),
    ),
    "max_new_tokens": ParamHelpSpec(
        title="Límite de secuencia",
        tech_name="max_new_tokens",
        what_it_does=(
            "Establece la duración máxima de audio generable en una sola llamada y dimensiona la caché KV en memoria."
        ),
        exact_config=(
            "Fija 'max_new_tokens' (256 a 4096) a razón de ~12,5 tokens por cada segundo de voz."
        ),
        what_to_expect=(
            "768 tokens (~60 s por oración) cubren holgadamente conversaciones frase por frase con bajo uso de VRAM. "
            "Aumentarlo a 1536–2048 solo es necesario para sintetizar párrafos extensos de una sola vez."
        ),
    ),
    "voice_audio_input": ParamHelpSpec(
        title="1. Muestra de audio (5 a 12 s)",
        tech_name="ref_audio",
        what_it_does=(
            "Proporciona la grabación base de donde se extraen el timbre, color vocal y estilo de locución."
        ),
        exact_config=(
            "Convierte el archivo o grabación a WAV mono PCM 16-bit, recorta silencios extremos (< -45 dBFS) "
            "y normaliza el pico a -1 dBFS."
        ),
        what_to_expect=(
            "Una toma clara de 5 a 12 segundos sin música de fondo ni filtros agresivos de cancelación de ruido "
            "produce la clonación más limpia y natural."
        ),
    ),
    "voice_transcript_input": ParamHelpSpec(
        title="2. Transcripción exacta",
        tech_name="ref_text",
        what_it_does=(
            "Alinea las palabras pronunciadas en la muestra con sus fonemas para no arrastrar sonidos al texto nuevo."
        ),
        exact_config=(
            "Guarda 'voices/<id>.txt' y alimenta 'ref_text' en el modo de aprendizaje en contexto (ICL)."
        ),
        what_to_expect=(
            "Escribir exactamente lo dicho (con signos de puntuación) habilita máxima fidelidad ICL. "
            "Si se deja en blanco, esa voz funcionará automáticamente en modo Solo timbre (x-vector)."
        ),
    ),
    "voice_id_input": ParamHelpSpec(
        title="3. Identificador",
        tech_name="voice_id",
        what_it_does=(
            "Asigna el nombre único con el que se guardará la voz en disco y se invocará desde la API."
        ),
        exact_config=(
            "Nombre base para 'voices/<id>.wav' (admite letras, números, guiones y guion bajo)."
        ),
        what_to_expect=(
            "Al registrar la primera voz, quedará seleccionada automáticamente como perfil activo del servidor."
        ),
    ),
    "hardware_mode": ParamHelpSpec(
        title="Estrategia de recursos",
        tech_name="hardware_mode",
        what_it_does=(
            "Define si el servidor elige por sí solo la configuración óptima según el hardware detectado "
            "o si permite fijar manualmente modelo y precisión."
        ),
        exact_config=(
            "En 'Automático' evalúa VRAM total, arquitectura CUDA (Compute Capability), Apple Metal o CPU al iniciar."
        ),
        what_to_expect=(
            "Automático adapta el proyecto a cualquier PC sin editar archivos: usa 1.7B en GPUs de 12+ GB, "
            "0.6B con CUDA Graphs en GPUs de 4 a 11 GB, float16 en arquitecturas previas a Ampere y float32 en CPU."
        ),
    ),
    "model_id": ParamHelpSpec(
        title="Checkpoint del modelo",
        tech_name="model_id",
        what_it_does=(
            "Selecciona el tamaño de la red neuronal Qwen3-TTS que se cargará desde Hugging Face o caché local."
        ),
        exact_config=(
            "Identificador pasado a 'FasterQwen3TTS.from_pretrained' / 'Qwen3TTSModel.from_pretrained'."
        ),
        what_to_expect=(
            "0.6B-Base consume ~2,3–3,5 GB de VRAM y prioriza baja latencia. 1.7B-Base ofrece mayor riqueza "
            "de matices en frases complejas y requiere ~6,5–8,5 GB de VRAM libre."
        ),
    ),
    "device": ParamHelpSpec(
        title="Dispositivo de cómputo",
        tech_name="device",
        what_it_does=(
            "Determina en qué procesador físico se ejecutan las operaciones matriciales del modelo."
        ),
        exact_config=(
            "Asigna el destino de tensores en PyTorch ('cuda:0', 'mps' o 'cpu')."
        ),
        what_to_expect=(
            "'cuda:0' activa aceleración por GPU NVIDIA y CUDA Graphs (más rápido que el tiempo real). "
            "'cpu' funciona en cualquier equipo usando RAM del sistema, con varios segundos de espera por frase."
        ),
    ),
    "dtype": ParamHelpSpec(
        title="Precisión numérica",
        tech_name="dtype",
        what_it_does=(
            "Define el formato de punto flotante con el que se almacenan y calculan los pesos en memoria."
        ),
        exact_config=(
            "Configura 'torch.bfloat16', 'torch.float16' o 'torch.float32' al cargar el modelo."
        ),
        what_to_expect=(
            "'bfloat16' es ideal en GPUs modernas (Compute >= 8.0) por estabilidad y mitad de uso de VRAM. "
            "'float16' se recomienda en GPUs anteriores (Compute 7.x). 'float32' se reserva para CPU."
        ),
    ),
    "attn_implementation": ParamHelpSpec(
        title="Motor de atención",
        tech_name="attn_implementation",
        what_it_does=(
            "Selecciona la implementación de kernels para las capas de atención del Transformer."
        ),
        exact_config=(
            "Pasa 'sdpa', 'flash_attention_2' o 'eager' al cargador del modelo."
        ),
        what_to_expect=(
            "'sdpa' utiliza los kernels optimizados integrados en PyTorch 2 sin dependencias externas. "
            "'flash_attention_2' se usa si el paquete 'flash-attn' está compilado (si no, cae a 'sdpa')."
        ),
    ),
    "preload_on_startup": ParamHelpSpec(
        title="Precarga al iniciar",
        tech_name="preload_on_startup",
        what_it_does=(
            "Controla si los pesos se cargan en memoria apenas arranca el proceso o al recibir la primera petición."
        ),
        exact_config=(
            "Ejecuta la carga y captura de CUDA Graphs durante el evento 'lifespan' de arranque de FastAPI."
        ),
        what_to_expect=(
            "Desactivado: inicio instantáneo con 0 MB de VRAM hasta que se use. "
            "Activado: el arranque tarda unos segundos más, pero evita cualquier demora inicial en la primera frase."
        ),
    ),
}

HELP_ICON_SVG = (
    '<svg class="mvs-help-svg" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<circle cx="12" cy="12" r="9.5"/>'
    '<path d="M9.3 9.2a2.8 2.8 0 0 1 5.3.9c0 1.9-2.6 2.3-2.6 3.9"/>'
    '<circle cx="12" cy="17.3" r="0.6" fill="currentColor"/>'
    "</svg>"
)


def render_param_label(key: str) -> str:
    """Genera un label limpio con icono plano (?) que muestra un tooltip flotante al pasar el mouse."""
    spec = PARAM_HELP[key]
    title = html.escape(spec.title)
    tech = html.escape(spec.tech_name)
    what = html.escape(spec.what_it_does)
    exact = html.escape(spec.exact_config)
    expect = html.escape(spec.what_to_expect)

    return f"""
<div class="mvs-field-header">
  <span class="mvs-field-title">{title}</span>
  <span class="mvs-tooltip-wrap" tabindex="0" aria-label="Ayuda sobre {title}">
    {HELP_ICON_SVG}
    <span class="mvs-floating-tooltip" role="tooltip">
      <span class="mvs-tt-head">
        <strong>{title}</strong>
        <code>{tech}</code>
      </span>
      <span class="mvs-tt-row"><em>Qué hace:</em> {what}</span>
      <span class="mvs-tt-row"><em>Qué configura:</em> {exact}</span>
      <span class="mvs-tt-row"><em>Qué esperar:</em> {expect}</span>
    </span>
  </span>
</div>
"""


CLAY_STUDIO_CSS = """
<style>
/* ==========================================================================
   Tokens Claymorphism sincronizados con moccadev-agent (light & dark)
   ========================================================================== */
:root,
body {
  --clay-bg: #ede7fb;
  --clay-surface: #f8f5ff;
  --clay-surface-alt: #efe9fc;
  --clay-track: #ddd3f7;
  --clay-ink: #2e2547;
  --clay-ink-soft: #4a3d6b;
  --clay-muted: #5e5478;
  --clay-primary: #6c4cf0;
  --clay-link: #5b3fd9;
  --clay-danger: #a3264a;
  --clay-danger-bg: #fcecef;
  --clay-ok: #2fa37c;
  --clay-ok-bg: #e6f7f1;
  --clay-warn: #9a5b13;
  --clay-warn-bg: #fef4e6;
  --clay-tooltip-bg: #231c38;
  --clay-tooltip-ink: #f6f3ff;
  --clay-tooltip-muted: #cbc2e8;

  --clay-radius-lg: 24px;
  --clay-radius-md: 16px;
  --clay-radius-sm: 13px;

  --clay-shadow: 10px 10px 24px rgba(40, 20, 90, 0.16), -6px -6px 16px rgba(255, 255, 255, 0.65),
    inset 3px 3px 6px rgba(255, 255, 255, 0.88), inset -4px -4px 10px rgba(88, 64, 160, 0.08);
  --clay-shadow-btn: 5px 5px 12px rgba(40, 20, 90, 0.18), -3px -3px 8px rgba(255, 255, 255, 0.6),
    inset 2px 2px 4px rgba(255, 255, 255, 0.7), inset -2px -2px 5px rgba(40, 20, 90, 0.11);
  --clay-shadow-pit: inset 4px 4px 9px rgba(88, 64, 160, 0.24),
    inset -4px -4px 9px rgba(255, 255, 255, 0.88);
}

.dark,
body.dark,
[data-theme='dark'] {
  --clay-bg: #1c1730;
  --clay-surface: #2a2340;
  --clay-surface-alt: #332b4d;
  --clay-track: #141024;
  --clay-ink: #f1ecff;
  --clay-ink-soft: #d6ccf2;
  --clay-muted: #b3a8d4;
  --clay-primary: #7355e6;
  --clay-link: #b9a8ff;
  --clay-danger: #ff8fa8;
  --clay-danger-bg: rgba(255, 143, 168, 0.14);
  --clay-ok: #5cd6b3;
  --clay-ok-bg: rgba(92, 214, 179, 0.14);
  --clay-warn: #f7c97e;
  --clay-warn-bg: rgba(247, 201, 126, 0.14);
  --clay-tooltip-bg: #151126;
  --clay-tooltip-ink: #f5f2ff;
  --clay-tooltip-muted: #c5bbe6;

  --clay-shadow: 10px 10px 24px rgba(0, 0, 0, 0.44), -6px -6px 16px rgba(255, 255, 255, 0.03),
    inset 3px 3px 6px rgba(255, 255, 255, 0.06), inset -4px -4px 10px rgba(0, 0, 0, 0.25);
  --clay-shadow-btn: 6px 6px 14px rgba(0, 0, 0, 0.42), -3px -3px 10px rgba(255, 255, 255, 0.03),
    inset 2px 2px 4px rgba(255, 255, 255, 0.06), inset -3px -3px 6px rgba(0, 0, 0, 0.28);
  --clay-shadow-pit: inset 4px 4px 10px rgba(0, 0, 0, 0.4),
    inset -4px -4px 10px rgba(255, 255, 255, 0.04);
}

body,
gradio-app,
.gradio-container {
  background: var(--clay-bg) !important;
  color: var(--clay-ink) !important;
  font-family: 'Nunito Variable', 'Nunito', system-ui, -apple-system, sans-serif !important;
}

.gradio-container {
  max-width: 1120px !important;
  margin: 0 auto !important;
  padding-top: 20px !important;
}

/* Evitar que contenedores de Gradio recorten los tooltips flotantes */
.gradio-container .clay-card,
.gradio-container .block:has(.mvs-tooltip-wrap),
.gradio-container .html-container:has(.mvs-tooltip-wrap),
.gradio-container .form:has(.mvs-tooltip-wrap),
.gradio-container .block:has(> .label-wrap) {
  overflow: visible !important;
}

.gradio-container .block:has(.mvs-tooltip-wrap:hover),
.gradio-container .block:has(.mvs-tooltip-wrap:focus-visible) {
  position: relative !important;
  z-index: 120 !important;
}

/* Tarjetas principales estilo Clay */
.gradio-container .clay-card {
  background: var(--clay-surface) !important;
  border: 0 !important;
  border-radius: var(--clay-radius-lg) !important;
  box-shadow: var(--clay-shadow) !important;
  padding: 22px !important;
  gap: 14px !important;
}

/* Limpiar bordes dobles internos que Gradio añade a bloques dentro de columnas */
.gradio-container .clay-card .block,
.gradio-container .clay-card .form {
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
}

/* Cabecera superior */
.mvs-topbar {
  background: var(--clay-surface);
  border-radius: var(--clay-radius-lg);
  box-shadow: var(--clay-shadow);
  padding: 16px 22px;
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 14px;
  margin-bottom: 6px;
}

.mvs-brand {
  display: flex;
  align-items: center;
  gap: 13px;
}

.mvs-brand-icon {
  width: 40px;
  height: 40px;
  border-radius: 14px;
  background: var(--clay-surface-alt);
  box-shadow: var(--clay-shadow-pit);
  color: var(--clay-primary);
  display: flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.mvs-brand h1 {
  margin: 0 !important;
  font-size: 1.15rem !important;
  font-weight: 800 !important;
  color: var(--clay-ink) !important;
  line-height: 1.2 !important;
}

.mvs-endpoint-line {
  font-size: 0.8rem;
  color: var(--clay-muted);
  margin-top: 2px;
}

.mvs-endpoint-line code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  background: var(--clay-surface-alt);
  color: var(--clay-ink);
  padding: 2px 8px;
  border-radius: 8px;
  font-weight: 700;
}

.mvs-hw-pill {
  background: var(--clay-surface-alt);
  box-shadow: var(--clay-shadow-pit);
  border-radius: 14px;
  padding: 8px 14px;
  font-size: 0.8rem;
  font-weight: 700;
  color: var(--clay-ink-soft);
  display: inline-flex;
  align-items: center;
  gap: 8px;
}

.mvs-dot {
  width: 8px;
  height: 8px;
  border-radius: 999px;
  display: inline-block;
  flex-shrink: 0;
}
.mvs-dot--ok { background: var(--clay-ok); }
.mvs-dot--idle { background: var(--clay-muted); opacity: 0.6; }

/* Pestañas (.tab-nav de Gradio estilizado como .clay-seg de Mocca) */
.gradio-container .tab-nav,
.gradio-container [role="tablist"] {
  display: inline-flex !important;
  gap: 4px !important;
  padding: 5px !important;
  background: var(--clay-track) !important;
  border: 0 !important;
  border-radius: var(--clay-radius-md) !important;
  box-shadow: var(--clay-shadow-pit) !important;
  margin-bottom: 10px !important;
}

.gradio-container .tab-nav button,
.gradio-container [role="tablist"] button {
  border: 0 !important;
  border-radius: var(--clay-radius-sm) !important;
  background: transparent !important;
  color: var(--clay-ink-soft) !important;
  font-weight: 800 !important;
  font-size: 0.88rem !important;
  padding: 8px 18px !important;
  transition: background 160ms ease, color 160ms ease, box-shadow 160ms ease !important;
  cursor: pointer !important;
}

.gradio-container .tab-nav button.selected,
.gradio-container [role="tablist"] button[aria-selected="true"] {
  background: var(--clay-primary) !important;
  color: #ffffff !important;
  box-shadow: var(--clay-shadow-btn) !important;
}

.gradio-container [role="tablist"] button[aria-selected="true"]::after {
  display: none !important;
}

/* Gradio fija una altura baja a la barra de pestañas y recorta el relieve */
.gradio-container .tab-wrapper,
.gradio-container .tab-container[role="tablist"],
.gradio-container [role="tablist"] button {
  height: auto !important;
  overflow: visible !important;
}

/* Inputs de texto y dropdowns (pista hundida .clay-pit) */
.gradio-container textarea,
.gradio-container input[type="text"],
.gradio-container input[type="number"] {
  background: var(--clay-surface-alt) !important;
  color: var(--clay-ink) !important;
  border: 0 !important;
  border-radius: var(--clay-radius-sm) !important;
  box-shadow: var(--clay-shadow-pit) !important;
  font-weight: 600 !important;
}

.gradio-container .clay-card .form:has(.wrap-inner),
.gradio-container .clay-card .block:has(.wrap-inner) {
  overflow: visible !important;
}

.gradio-container .wrap-inner {
  background: var(--clay-surface) !important;
  color: var(--clay-ink) !important;
  border: 0 !important;
  border-radius: var(--clay-radius-sm) !important;
  box-shadow: var(--clay-shadow-btn) !important;
  font-weight: 700 !important;
  cursor: pointer;
}

.gradio-container .wrap-inner input {
  background: transparent !important;
  box-shadow: none !important;
  cursor: pointer;
}

.gradio-container .wrap-inner .icon-wrap {
  color: var(--clay-primary) !important;
}

.gradio-container input[type="range"],
.gradio-container input[type="checkbox"],
.gradio-container input[type="radio"] {
  accent-color: var(--clay-primary) !important;
}

/* Variables del tema de Gradio llevadas a los tokens clay (claro y oscuro) */
.gradio-container {
  --background-fill-primary: var(--clay-surface);
  --background-fill-secondary: var(--clay-surface-alt);
  --border-color-primary: transparent;
  --input-background-fill: var(--clay-surface-alt);
  --block-label-background-fill: var(--clay-surface-alt);
  --block-label-text-color: var(--clay-ink-soft);
  --body-text-color: var(--clay-ink);
  --body-text-color-subdued: var(--clay-muted);
  --table-even-background-fill: var(--clay-surface);
  --table-odd-background-fill: var(--clay-surface-alt);
  --table-border-color: transparent;
}

/* Ancho útil idéntico en todas las secciones */
html {
  scrollbar-gutter: stable;
}

.gradio-container .html-container:has(> .prose > .mvs-topbar),
.gradio-container .html-container:has(> .prose > .mvs-steps) {
  padding: 0 !important;
}

.gradio-container .clay-card .block:not(.mvs-clean-audio):not(:has(.label-wrap)),
.gradio-container .clay-card .html-container {
  padding-left: 0 !important;
  padding-right: 0 !important;
}

/* Selector de tema, sobre la cabecera */
.gradio-container .mvs-header {
  position: relative;
}

.gradio-container .mvs-theme-toggle {
  position: absolute;
  top: 16px;
  right: 22px;
  width: auto !important;
  gap: 8px;
  padding: 8px 14px !important;
}

.mvs-theme-toggle::before {
  content: '';
  width: 16px;
  height: 16px;
  background: currentColor;
  mask: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Cpath d='M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z'/%3E%3C/svg%3E")
    center / contain no-repeat;
}

.dark .mvs-theme-toggle::before {
  mask-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 24 24' fill='none' stroke='black' stroke-width='2' stroke-linecap='round' stroke-linejoin='round'%3E%3Ccircle cx='12' cy='12' r='4'/%3E%3Cpath d='M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41'/%3E%3C/svg%3E");
}

.mvs-topbar {
  padding-right: 180px !important;
}

@media (max-width: 640px) {
  .gradio-container .mvs-theme-toggle {
    position: static;
    width: 100% !important;
  }

  .mvs-topbar {
    padding-right: 22px !important;
  }
}

/* Desplegables: sin la caja gris de Gradio, lista flotante en relieve */
.gradio-container .wrap:has(> .wrap-inner) {
  background: transparent !important;
  border: 0 !important;
  box-shadow: none !important;
}

.gradio-container ul.options {
  background: var(--clay-surface) !important;
  color: var(--clay-ink) !important;
  border: 0 !important;
  border-radius: var(--clay-radius-md) !important;
  box-shadow: var(--clay-shadow) !important;
  padding: 6px !important;
}

.gradio-container ul.options li {
  border-radius: var(--clay-radius-sm);
}

/* Opciones de radio como botones clay */
.gradio-container label:has(> input[type="radio"]) {
  background: var(--clay-surface) !important;
  color: var(--clay-ink) !important;
  border: 0 !important;
  border-radius: var(--clay-radius-md) !important;
  box-shadow: var(--clay-shadow-btn) !important;
  padding: 10px 16px !important;
  font-weight: 800;
}

.gradio-container label:has(> input[type="radio"]:checked) {
  background: var(--clay-primary) !important;
  color: #ffffff !important;
}

.gradio-container label:has(> input[type="radio"]:checked) input {
  border: 2px solid #ffffff !important;
}

.gradio-container input[type="checkbox"] {
  border: 0 !important;
  border-radius: 6px !important;
  box-shadow: var(--clay-shadow-pit) !important;
}

.gradio-container .source-selection {
  border: 0 !important;
  gap: 12px;
  padding: 8px 0 !important;
}

.gradio-container .source-selection button {
  display: grid;
  place-items: center;
  width: 40px;
  height: 36px;
  background: var(--clay-surface) !important;
  color: var(--clay-ink-soft) !important;
  border: 0 !important;
  border-radius: 12px !important;
  box-shadow: var(--clay-shadow-btn) !important;
  cursor: pointer;
}

.gradio-container .source-selection button.selected {
  background: var(--clay-primary) !important;
  color: #ffffff !important;
}

.gradio-container .reset-button,
.gradio-container .icon-button-wrapper {
  background: var(--clay-surface) !important;
  border: 0 !important;
  border-radius: 10px !important;
  box-shadow: var(--clay-shadow-btn) !important;
}

.gradio-container [data-testid="block-label"] {
  border: 0 !important;
  border-radius: 10px !important;
  box-shadow: var(--clay-shadow-btn) !important;
}

.gradio-container .table-wrap {
  border-radius: var(--clay-radius-sm) !important;
  box-shadow: var(--clay-shadow-pit) !important;
  overflow: hidden;
}

/* Gradio pinta deslizadores, pestaña activa y selectores con su propio acento */
.gradio-container {
  --color-accent: var(--clay-primary);
  --slider-color: var(--clay-primary);
  --checkbox-background-color-selected: var(--clay-primary);
  --checkbox-border-color-selected: var(--clay-primary);
  --checkbox-border-color-focus: var(--clay-primary);
  --loader-color: var(--clay-primary);
}

.gradio-container .mvs-actions {
  justify-content: flex-end;
}

.gradio-container .mvs-actions button {
  flex: 0 0 auto;
  width: auto;
  min-width: 240px;
}

.gradio-container .mvs-segmented .wrap {
  display: grid;
  grid-template-columns: 1fr 1fr;
}

.mvs-steps {
  background: var(--clay-surface);
  border-radius: var(--clay-radius-lg);
  box-shadow: var(--clay-shadow);
  padding: 18px 22px;
}

.mvs-steps h2 {
  margin: 0 0 12px !important;
  font-size: 1rem !important;
  color: var(--clay-ink) !important;
}

.mvs-steps ol {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
  gap: 16px;
  margin: 0 !important;
  padding: 0 !important;
  counter-reset: paso;
}

.mvs-steps li {
  counter-increment: paso;
  list-style: none;
  margin: 0 !important;
  font-size: 0.83rem;
  line-height: 1.5;
  color: var(--clay-muted);
}

.mvs-steps li::before {
  content: counter(paso);
  display: inline-block;
  width: 22px;
  height: 22px;
  margin-right: 8px;
  border-radius: 999px;
  background: var(--clay-primary);
  color: #ffffff;
  text-align: center;
  line-height: 22px;
  font-weight: 800;
}

.mvs-steps li strong {
  color: var(--clay-ink);
}

.mvs-steps li span {
  display: block;
  margin-top: 6px;
}

/* Botones Claymorphism */
.gradio-container button.primary,
.gradio-container button.secondary,
.gradio-container button.stop {
  border: 0 !important;
  border-radius: var(--clay-radius-md) !important;
  box-shadow: var(--clay-shadow-btn) !important;
  font-weight: 800 !important;
  cursor: pointer !important;
  transition: transform 140ms ease, opacity 140ms ease !important;
}

.gradio-container button.primary {
  background: var(--clay-primary) !important;
  color: #ffffff !important;
}

.gradio-container button.secondary {
  background: var(--clay-surface) !important;
  color: var(--clay-ink) !important;
}

.gradio-container button.stop {
  background: var(--clay-surface) !important;
  color: var(--clay-danger) !important;
}

.gradio-container button.primary:active,
.gradio-container button.secondary:active,
.gradio-container button.stop:active {
  transform: scale(0.98) !important;
}

/* Acordeón de revelación progresiva */
.gradio-container .clay-card .block:has(> .label-wrap) {
  background: var(--clay-surface) !important;
  border-radius: var(--clay-radius-md) !important;
  box-shadow: var(--clay-shadow-btn) !important;
  border: 0 !important;
  padding: 8px 10px 8px 16px !important;
}

.gradio-container .label-wrap {
  align-items: center;
  cursor: pointer;
}

.gradio-container .label-wrap .icon {
  display: grid;
  place-items: center;
  width: 30px;
  height: 30px;
  border-radius: 10px;
  background: var(--clay-surface-alt);
  box-shadow: var(--clay-shadow-btn);
  color: var(--clay-primary);
}

/* ==========================================================================
   EXCEPCIÓN EXPLÍCITA: Audio y Ondas (plano, limpio, líneas finas nativas)
   ========================================================================== */
.gradio-container .mvs-clean-audio .block,
.gradio-container .mvs-clean-audio *:not(button):not(.source-selection) {
  box-shadow: none !important;
}

.gradio-container .clay-card .block.mvs-clean-audio {
  background: var(--clay-surface-alt) !important;
  border: 0 !important;
  border-radius: var(--clay-radius-md) !important;
  box-shadow: var(--clay-shadow-pit) !important;
  padding: 10px !important;
  overflow: hidden !important;
}

/* ==========================================================================
   Labels + Icono (?) plano con Tooltip Flotante al pasar el mouse (:hover)
   ========================================================================== */
.mvs-field-header {
  display: flex;
  align-items: center;
  gap: 6px;
  margin-top: 2px;
  margin-bottom: -6px;
  position: relative;
}

.mvs-field-title {
  font-size: 0.88rem;
  font-weight: 700;
  color: var(--clay-ink-soft);
}

.mvs-tooltip-wrap {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: var(--clay-muted);
  cursor: help;
  outline: none;
  padding: 2px;
  border-radius: 999px;
  transition: color 140ms ease;
}

.mvs-help-svg {
  width: 15px;
  height: 15px;
  display: block;
}

.mvs-tooltip-wrap:hover,
.mvs-tooltip-wrap:focus-visible {
  color: var(--clay-link);
}

.mvs-floating-tooltip {
  position: absolute;
  left: 0;
  top: calc(100% + 8px);
  width: min(340px, 100%);
  padding: 12px 14px;
  border-radius: 14px;
  background: var(--clay-tooltip-bg);
  --body-text-color: var(--clay-tooltip-ink);
  color: var(--clay-tooltip-ink);
  box-shadow: 0 14px 32px rgba(0, 0, 0, 0.34), inset 2px 2px 4px rgba(255, 255, 255, 0.1),
    inset -3px -3px 6px rgba(0, 0, 0, 0.3);
  font-size: 0.79rem;
  font-weight: 500;
  line-height: 1.45;
  z-index: 9999;
  opacity: 0;
  visibility: hidden;
  transform: translateY(4px);
  pointer-events: none;
  transition: opacity 150ms ease, transform 150ms ease, visibility 150ms ease;
  display: flex;
  flex-direction: column;
  gap: 6px;
}

.mvs-tooltip-wrap:hover .mvs-floating-tooltip,
.mvs-tooltip-wrap:focus-visible .mvs-floating-tooltip {
  opacity: 1;
  visibility: visible;
  transform: translateY(0);
}

.mvs-tt-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 8px;
  padding-bottom: 5px;
  border-bottom: 1px solid rgba(255, 255, 255, 0.14);
}

.mvs-tt-head strong {
  font-weight: 800;
  color: #ffffff;
}

.mvs-tt-head code {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.72rem;
  padding: 1px 6px;
  border-radius: 6px;
  background: rgba(255, 255, 255, 0.12);
  color: var(--clay-tooltip-muted);
}

.mvs-tt-row em {
  font-style: normal;
  font-weight: 700;
  color: #c4b5fd;
}

/* Tarjetas informativas internas (Sistema / Diagnóstico de señal) */
.mvs-pit-box {
  background: var(--clay-surface-alt);
  box-shadow: var(--clay-shadow-pit);
  border-radius: var(--clay-radius-sm);
  padding: 13px 15px;
  font-size: 0.83rem;
  line-height: 1.5;
}

.mvs-kv-grid {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
  column-gap: 32px;
}

.mvs-kv-row {
  display: flex;
  justify-content: space-between;
  gap: 12px;
  padding: 4px 0;
}

.mvs-kv-row span:first-child {
  color: var(--clay-muted);
}

.mvs-kv-row span:last-child {
  font-weight: 700;
  text-align: right;
}

.mvs-meter-track {
  height: 10px;
  border-radius: 999px;
  background: var(--clay-surface-alt);
  box-shadow: var(--clay-shadow-pit);
  overflow: hidden;
  margin-top: 6px;
}

.mvs-meter-fill {
  height: 100%;
  border-radius: 999px;
  background: var(--clay-primary);
  transition: width 220ms ease;
}

.mvs-signal-banner {
  border-radius: 12px;
  padding: 9px 13px;
  font-size: 0.8rem;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
}
.mvs-signal--ok { background: var(--clay-ok-bg); color: var(--clay-ok); }
.mvs-signal--warn { background: var(--clay-warn-bg); color: var(--clay-warn); }
.mvs-signal--err { background: var(--clay-danger-bg); color: var(--clay-danger); }

.mvs-subtle-caption {
  font-size: 0.78rem;
  color: var(--clay-muted);
  font-weight: 600;
}

@media (prefers-reduced-motion: reduce) {
  .mvs-floating-tooltip,
  .mvs-meter-fill,
  .gradio-container button {
    transition: none !important;
  }
}
</style>
"""
