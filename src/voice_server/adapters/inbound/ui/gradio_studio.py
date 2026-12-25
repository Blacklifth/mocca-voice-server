"""Adaptador de Entrada UI: Estudio Claymorphism en Gradio con auto-detección y auto-guardado."""

from __future__ import annotations

import html
import io
from dataclasses import replace
from pathlib import Path
from typing import Any

import gradio as gr
import numpy as np
import soundfile as sf

from voice_server.adapters.inbound.ui.param_help import CLAY_STUDIO_CSS, render_param_label
from voice_server.application.manage_settings import ManageSettingsUseCase
from voice_server.application.synthesize_speech import SynthesizeCommand, SynthesizeSpeechUseCase
from voice_server.application.voice_catalog import VoiceCatalogUseCase
from voice_server.domain.exceptions import DomainError
from voice_server.domain.models import (
    KNOWN_MODELS,
    LANGUAGE_LABELS_ES,
    SUPPORTED_LANGUAGES,
    DetectedHardware,
    EngineStatus,
    HardwareRecommendation,
    RuntimeSettings,
)

MODE_ICL_LABEL = "Contexto completo (ICL)"
MODE_XVEC_LABEL = "Solo timbre (x-vector)"

HW_MODE_AUTO_LABEL = "Automático (según este equipo)"
HW_MODE_MANUAL_LABEL = "Manual"

MIC_ICON_SVG = (
    '<svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
    'stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">'
    '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/>'
    '<path d="M19 10v2a7 7 0 0 1-14 0v-2"/>'
    '<line x1="12" x2="12" y1="19" y2="22"/>'
    "</svg>"
)

# Gradio marca el modo oscuro con la clase `dark` en <body>.
TOGGLE_THEME_JS = """
() => {
  const dark = document.body.classList.toggle('dark');
  localStorage.setItem('mvs-theme', dark ? 'dark' : 'light');
}
"""

RESTORE_THEME_JS = """
() => {
  const saved = localStorage.getItem('mvs-theme');
  if (saved) document.body.classList.toggle('dark', saved === 'dark');
}
"""

STEPS_HTML = """
<section class="mvs-steps">
  <h2>Cómo usar tus voces</h2>
  <ol>
    <li><strong>Registra</strong><span>En <b>Voces</b>, sube o graba de 5 a 12 segundos, escribe lo que se dice y ponle un identificador.</span></li>
    <li><strong>Prueba</strong><span>En <b>Estudio</b>, elige la voz y pulsa <b>Sintetizar prueba</b>.</span></li>
    <li><strong>Conecta</strong><span>En Mocca, abre <b>Ajustes → Personaje → Voz de Mocca → Servidor local</b> y pega el endpoint.</span></li>
  </ol>
</section>
"""


def _mode_to_bool(mode_label: str) -> bool:
    return mode_label == MODE_XVEC_LABEL


def _bool_to_mode(x_vector_only: bool) -> str:
    return MODE_XVEC_LABEL if x_vector_only else MODE_ICL_LABEL


def _hw_label_to_mode(label: str) -> str:
    return "manual" if label == HW_MODE_MANUAL_LABEL else "auto"


def _hw_mode_to_label(mode: str) -> str:
    return HW_MODE_MANUAL_LABEL if mode == "manual" else HW_MODE_AUTO_LABEL


def _short_model_name(model_id: str) -> str:
    if "1.7B" in model_id:
        return "Qwen3-TTS 1.7B"
    if "0.6B" in model_id:
        return "Qwen3-TTS 0.6B"
    return model_id.split("/")[-1]


def _render_topbar_html(st: EngineStatus, hw: DetectedHardware, endpoint_url: str) -> str:
    dot_cls = "mvs-dot mvs-dot--ok" if st.loaded else "mvs-dot mvs-dot--idle"
    short_model = html.escape(_short_model_name(st.model_id))
    dev_name = html.escape(hw.device_name)

    if hw.vram_total_mb > 0:
        used_gb = st.vram_allocated_mb / 1024.0
        total_gb = hw.vram_total_mb / 1024.0
        state_txt = (
            f"{dev_name} · {used_gb:.1f} / {total_gb:.1f} GB VRAM · {short_model}"
            if st.loaded
            else f"{dev_name} ({total_gb:.1f} GB VRAM) · En espera · {short_model}"
        )
    else:
        state_txt = f"{dev_name} · {'Activo' if st.loaded else 'En espera'} · {short_model}"

    safe_url = html.escape(endpoint_url)
    return f"""
{CLAY_STUDIO_CSS}
<header class="mvs-topbar">
  <div class="mvs-brand">
    <div class="mvs-brand-icon">{MIC_ICON_SVG}</div>
    <div>
      <h1>Mocca Voice Server</h1>
      <div class="mvs-endpoint-line">
        Endpoint OpenAI local: <code>{safe_url}</code>
      </div>
    </div>
  </div>
  <div class="mvs-hw-pill">
    <span class="{dot_cls}"></span>
    <span>{state_txt}</span>
  </div>
</header>
"""


def _render_hardware_card_html(st: EngineStatus, hw: DetectedHardware) -> str:
    dev_name = html.escape(hw.device_name)
    arch = html.escape(hw.architecture_summary)
    engine_state = "Cargado en memoria" if st.loaded else "En espera (carga automática al primer uso)"
    backend_name = html.escape(st.engine_name)

    vram_block = ""
    if hw.vram_total_mb > 0:
        pct = min(100.0, max(0.0, (st.vram_allocated_mb / hw.vram_total_mb) * 100.0))
        used_gb = st.vram_allocated_mb / 1024.0
        tot_gb = hw.vram_total_mb / 1024.0
        vram_block = f"""
        <div style="margin-top: 12px;">
          <div class="mvs-kv-row">
            <span>Memoria de video</span>
            <span>{used_gb:.2f} / {tot_gb:.2f} GB ({pct:.0f}%)</span>
          </div>
          <div class="mvs-meter-track">
            <div class="mvs-meter-fill" style="width: {pct:.1f}%;"></div>
          </div>
        </div>
        """

    cached = ", ".join(html.escape(v) for v in st.cached_voices) if st.cached_voices else "Ninguna aún"
    return f"""
<div class="mvs-pit-box">
  <div class="mvs-kv-grid">
    <div class="mvs-kv-row"><span>Acelerador</span><span>{dev_name}</span></div>
    <div class="mvs-kv-row"><span>Arquitectura</span><span>{arch}</span></div>
    <div class="mvs-kv-row"><span>RAM del sistema</span><span>{hw.system_ram_gb:.1f} GB</span></div>
    <div class="mvs-kv-row"><span>Estado del motor</span><span>{engine_state}</span></div>
    <div class="mvs-kv-row"><span>Runtime activo</span><span>{backend_name}</span></div>
    <div class="mvs-kv-row"><span>Voces en caché</span><span>{cached}</span></div>
  </div>
  {vram_block}
</div>
"""


def _render_auto_strategy_html(rec: HardwareRecommendation, mode: str, current: RuntimeSettings) -> str:
    if mode == "manual":
        model_txt = html.escape(current.model_id)
        dev_txt = html.escape(f"{current.device} · {current.dtype} · {current.attn_implementation}")
        return f"""
<div class="mvs-pit-box">
  <div style="font-weight: 800; margin-bottom: 4px;">Configuración manual activa</div>
  <div class="mvs-subtle-caption">Modelo: <code>{model_txt}</code> ({dev_txt})</div>
</div>
"""
    title = html.escape(rec.tier_title)
    reason = html.escape(rec.rationale)
    return f"""
<div class="mvs-pit-box">
  <div style="font-weight: 800; margin-bottom: 4px;">Perfil aplicado: {title}</div>
  <div class="mvs-subtle-caption">{reason}</div>
</div>
"""


def _format_voices_table(voices_uc: VoiceCatalogUseCase, default_voice: str) -> list[list[Any]]:
    rows: list[list[Any]] = []
    for v in voices_uc.list_voices():
        status_txt = "Activa" if v.id == default_voice else "Disponible"
        mode_txt = "ICL con transcripción" if v.has_transcript else "Solo timbre (x-vector)"
        preview = (v.transcript[:85] + "…") if len(v.transcript) > 85 else (v.transcript or "Sin transcripción")
        rows.append([v.id, status_txt, mode_txt, preview])
    return rows


def build_gradio_studio(
    synthesize_uc: SynthesizeSpeechUseCase,
    voices_uc: VoiceCatalogUseCase,
    settings_uc: ManageSettingsUseCase,
    endpoint_url: str = "http://localhost:8880/v1",
) -> gr.Blocks:
    """Construye la aplicación Gradio Claymorphism alineada con el sistema visual de Mocca."""

    def _voice_choices() -> list[str]:
        return [v.id for v in voices_uc.list_voices()]

    def _selected_voice_value() -> str | None:
        choices = _voice_choices()
        cfg = settings_uc.current
        if cfg.default_voice in choices:
            return cfg.default_voice
        return choices[0] if choices else None

    def _language_choices() -> list[tuple[str, str]]:
        st = settings_uc.engine_status()
        codes = list(dict.fromkeys([*st.supported_languages, *SUPPORTED_LANGUAGES]))
        return [(LANGUAGE_LABELS_ES.get(code, code), code) for code in codes]

    def _mem_button_label(loaded: bool) -> str:
        return "Liberar memoria de video" if loaded else "Precargar modelo en memoria"

    init_cfg = settings_uc.current
    init_status = settings_uc.engine_status()
    init_hw = settings_uc.detected_hardware
    init_rec = settings_uc.recommendation
    model_choices = list(dict.fromkeys([init_cfg.model_id, *KNOWN_MODELS]))
    device_choices = list(dict.fromkeys([init_hw.device_id, init_cfg.device, "cuda:0", "cpu"]))

    with gr.Blocks(title="Mocca Voice Server") as demo:
        with gr.Column(elem_classes=["mvs-header"]):
            topbar_html = gr.HTML(_render_topbar_html(init_status, init_hw, endpoint_url))
            btn_theme = gr.Button("Cambiar tema", size="sm", elem_classes=["mvs-theme-toggle"])
        btn_theme.click(None, js=TOGGLE_THEME_JS)
        demo.load(None, js=RESTORE_THEME_JS)
        gr.HTML(STEPS_HTML)

        with gr.Tabs():
            # =================================================================
            # VISTA 1: ESTUDIO (secciones apiladas, auto-guardado, 1 CTA)
            # =================================================================
            with gr.Tab("Estudio"):
                with gr.Column(elem_classes=["clay-card"]):
                    gr.Markdown("### Voz y parámetros activos")

                    with gr.Row():
                        with gr.Column(min_width=240):
                            gr.HTML(render_param_label("default_voice"))
                            voice_dropdown = gr.Dropdown(
                                choices=_voice_choices(),
                                value=_selected_voice_value(),
                                show_label=False,
                                interactive=True,
                            )
                        with gr.Column(min_width=240):
                            gr.HTML(render_param_label("default_language"))
                            language_dropdown = gr.Dropdown(
                                choices=_language_choices(),
                                value=init_cfg.default_language,
                                show_label=False,
                                interactive=True,
                            )
                        with gr.Column(min_width=240):
                            gr.HTML(render_param_label("base_speed"))
                            speed_slider = gr.Slider(
                                minimum=0.70,
                                maximum=1.40,
                                step=0.05,
                                value=init_cfg.base_speed,
                                show_label=False,
                            )

                    with gr.Accordion("Ajustes avanzados del modelo", open=False):
                        gr.HTML(render_param_label("x_vector_only_mode"))
                        clone_mode_radio = gr.Radio(
                            choices=[MODE_ICL_LABEL, MODE_XVEC_LABEL],
                            value=_bool_to_mode(init_cfg.x_vector_only_mode),
                            show_label=False,
                            interactive=True,
                        )

                        with gr.Row():
                            with gr.Column():
                                gr.HTML(render_param_label("temperature"))
                                temp_slider = gr.Slider(
                                    minimum=0.10,
                                    maximum=1.50,
                                    step=0.05,
                                    value=init_cfg.temperature,
                                    show_label=False,
                                )
                            with gr.Column():
                                gr.HTML(render_param_label("top_p"))
                                top_p_slider = gr.Slider(
                                    minimum=0.10,
                                    maximum=1.00,
                                    step=0.01,
                                    value=init_cfg.top_p,
                                    show_label=False,
                                )

                        with gr.Row():
                            with gr.Column():
                                gr.HTML(render_param_label("top_k"))
                                top_k_slider = gr.Slider(
                                    minimum=1,
                                    maximum=100,
                                    step=1,
                                    value=init_cfg.top_k,
                                    show_label=False,
                                )
                            with gr.Column():
                                gr.HTML(render_param_label("repetition_penalty"))
                                rep_pen_slider = gr.Slider(
                                    minimum=1.00,
                                    maximum=1.50,
                                    step=0.01,
                                    value=init_cfg.repetition_penalty,
                                    show_label=False,
                                )

                        gr.HTML(render_param_label("max_new_tokens"))
                        max_tokens_slider = gr.Slider(
                            minimum=256,
                            maximum=4096,
                            step=128,
                            value=init_cfg.max_new_tokens,
                            show_label=False,
                        )

                        gr.HTML(render_param_label("fallback_to_default_voice"))
                        fallback_checkbox = gr.Checkbox(
                            value=init_cfg.fallback_to_default_voice,
                            label="Usar la voz activa cuando un cliente solicite un ID inexistente",
                        )

                        with gr.Row(elem_classes=["mvs-actions"]):
                            btn_reset_defaults = gr.Button(
                                "Restablecer valores recomendados",
                                variant="secondary",
                                size="sm",
                            )

                    autosave_caption = gr.HTML(
                        '<div class="mvs-subtle-caption">Cambios sincronizados automáticamente con /v1/audio/speech</div>'
                    )

                with gr.Column(elem_classes=["clay-card"]):
                    gr.Markdown("### Prueba rápida")
                    test_text = gr.Textbox(
                        show_label=False,
                        lines=3,
                        placeholder="Escribe una frase para escuchar la voz activa...",
                        value="Hola, soy Mocca. Ya estoy conectada a tu servidor de voz local y lista para conversar.",
                    )

                    with gr.Row(elem_classes=["mvs-actions"]):
                        btn_test = gr.Button("Sintetizar prueba", variant="primary")

                    # Audio plano sin claymorphism: conserva las líneas finas nativas de la onda
                    audio_out = gr.Audio(
                        label="Resultado",
                        type="numpy",
                        autoplay=True,
                        elem_classes=["mvs-clean-audio"],
                    )
                    studio_feedback = gr.HTML(
                        '<div class="mvs-subtle-caption">Pulsa Sintetizar prueba para escuchar y medir el tiempo de respuesta.</div>'
                    )

                    with gr.Accordion("Cómo conectar con Mocca u otros clientes OpenAI", open=False):
                        gr.Markdown(
                            f"1. En Mocca abre **Ajustes → Personaje → Voz de Mocca → Servidor local**.\n"
                            f"2. **Dirección del servidor:** `{endpoint_url}`\n"
                            f"3. **Modelo:** `qwen3-tts` · **Voz:** el ID activo elegido a la izquierda."
                        )

            # =================================================================
            # VISTA 2: VOCES (Flujo numerado 1-2-3, ondas limpias, 1 CTA)
            # =================================================================
            with gr.Tab("Voces"):
                with gr.Column(elem_classes=["clay-card"]):
                    gr.Markdown("### Registrar voz")
                    gr.HTML(
                        '<div class="mvs-subtle-caption">Las muestras se almacenan solo en tu carpeta local <code>voices/</code> (excluida de Git).</div>'
                    )

                    gr.HTML(render_param_label("voice_audio_input"))
                    new_voice_audio = gr.Audio(
                        sources=["upload", "microphone"],
                        type="filepath",
                        show_label=False,
                        elem_classes=["mvs-clean-audio"],
                    )
                    mic_level_diagnostic = gr.HTML("")

                    gr.HTML(render_param_label("voice_transcript_input"))
                    new_voice_transcript = gr.Textbox(
                        lines=2,
                        placeholder="Escribe literalmente lo que se pronuncia en el audio (opcional para modo Solo timbre)...",
                        show_label=False,
                    )

                    gr.HTML(render_param_label("voice_id_input"))
                    new_voice_id = gr.Textbox(
                        placeholder="voz_principal",
                        show_label=False,
                    )

                    with gr.Row(elem_classes=["mvs-actions"]):
                        btn_save_voice = gr.Button("Registrar voz", variant="primary")
                    voice_feedback = gr.HTML("")

                with gr.Column(elem_classes=["clay-card"]):
                    gr.Markdown("### Voces instaladas")
                    voices_table = gr.Dataframe(
                        headers=["Identificador", "Estado", "Modo", "Transcripción"],
                        value=_format_voices_table(voices_uc, init_cfg.default_voice),
                        interactive=False,
                    )

                    gr.HTML('<hr style="border:0; border-top:1px solid rgba(127,127,127,0.18); margin:6px 0;">')
                    delete_voice_selector = gr.Dropdown(
                        choices=_voice_choices(),
                        value=None,
                        show_label=False,
                        container=False,
                        info="Selecciona una voz si deseas borrarla del disco",
                    )
                    with gr.Row(elem_classes=["mvs-actions"]):
                        btn_delete_voice = gr.Button("Eliminar del disco", variant="stop")

            # =================================================================
            # VISTA 3: SISTEMA (Auto-detección universal + Manual progresivo)
            # =================================================================
            with gr.Tab("Sistema"):
                with gr.Column(elem_classes=["clay-card"]):
                    gr.Markdown("### Equipo detectado")
                    hw_card_html = gr.HTML(_render_hardware_card_html(init_status, init_hw))
                    with gr.Row(elem_classes=["mvs-actions"]):
                        btn_toggle_vram = gr.Button(
                            _mem_button_label(init_status.loaded),
                            variant="secondary",
                        )
                    hw_mem_feedback = gr.HTML("")

                with gr.Column(elem_classes=["clay-card"]):
                    gr.HTML(render_param_label("hardware_mode"))
                    hw_mode_radio = gr.Radio(
                        choices=[HW_MODE_AUTO_LABEL, HW_MODE_MANUAL_LABEL],
                        value=_hw_mode_to_label(init_cfg.hardware_mode),
                        show_label=False,
                        interactive=True,
                        elem_classes=["mvs-segmented"],
                    )

                    strategy_summary_html = gr.HTML(
                        _render_auto_strategy_html(init_rec, init_cfg.hardware_mode, init_cfg)
                    )

                    # Bloque técnico oculto por defecto cuando está en Automático
                    with gr.Column(visible=(init_cfg.hardware_mode == "manual")) as manual_box:
                        gr.HTML(render_param_label("model_id"))
                        model_dropdown = gr.Dropdown(
                            choices=model_choices,
                            value=init_cfg.model_id,
                            allow_custom_value=True,
                            show_label=False,
                        )

                        with gr.Row():
                            with gr.Column():
                                gr.HTML(render_param_label("device"))
                                device_dropdown = gr.Dropdown(
                                    choices=device_choices,
                                    value=init_cfg.device,
                                    allow_custom_value=True,
                                    show_label=False,
                                )
                            with gr.Column():
                                gr.HTML(render_param_label("dtype"))
                                dtype_dropdown = gr.Dropdown(
                                    choices=["bfloat16", "float16", "float32"],
                                    value=init_cfg.dtype,
                                    show_label=False,
                                )
                            with gr.Column():
                                gr.HTML(render_param_label("attn_implementation"))
                                attn_dropdown = gr.Dropdown(
                                    choices=["sdpa", "flash_attention_2", "eager"],
                                    value=init_cfg.attn_implementation,
                                    show_label=False,
                                )

                        with gr.Row(elem_classes=["mvs-actions"]):
                            btn_apply_manual = gr.Button("Aplicar cambios de motor", variant="primary")

                    gr.HTML(render_param_label("preload_on_startup"))
                    preload_checkbox = gr.Checkbox(
                        value=init_cfg.preload_on_startup,
                        label="Precargar el modelo en memoria automáticamente al iniciar el servidor",
                    )
                    hw_cfg_feedback = gr.HTML("")

        # =====================================================================
        # HANDLERS CONECTADOS A LOS CASOS DE USO
        # =====================================================================
        def _refresh_system_views() -> tuple[str, str, str]:
            st = settings_uc.engine_status()
            hw = settings_uc.detected_hardware
            return (
                _render_topbar_html(st, hw, endpoint_url),
                _render_hardware_card_html(st, hw),
                _mem_button_label(st.loaded),
            )

        async def on_autosave_generation(
            voice_id: str | None,
            fallback_def: bool,
            lang: str,
            clone_mode: str,
            temp: float,
            top_p: float,
            top_k: int,
            rep_pen: float,
            max_tokens: int,
            base_speed: float,
        ):
            try:
                updated = replace(
                    settings_uc.current,
                    default_voice=(voice_id or "").strip(),
                    fallback_to_default_voice=bool(fallback_def),
                    default_language=lang,
                    x_vector_only_mode=_mode_to_bool(clone_mode),
                    temperature=float(temp),
                    top_p=float(top_p),
                    top_k=int(top_k),
                    repetition_penalty=float(rep_pen),
                    max_new_tokens=int(max_tokens),
                    base_speed=float(base_speed),
                )
                saved = await settings_uc.update_generation_settings(updated)
                return (
                    ('<div class="mvs-subtle-caption" style="color: var(--clay-ok);">'
                    "Configuración guardada y activa en /v1/audio/speech"
                    "</div>"),
                    _format_voices_table(voices_uc, saved.default_voice),
                )
            except DomainError as exc:
                return (
                    (f'<div class="mvs-subtle-caption" style="color: var(--clay-danger);">'
                    f"{html.escape(exc.message)}</div>"),
                    _format_voices_table(voices_uc, settings_uc.current.default_voice),
                )

        async def on_reset_recommended(voice_id: str | None):
            defaults = RuntimeSettings()
            rec = settings_uc.recommendation
            target_tokens = (
                rec.max_new_tokens
                if settings_uc.current.hardware_mode == "auto"
                else settings_uc.current.max_new_tokens
            )
            updated = replace(
                settings_uc.current,
                default_voice=(voice_id or settings_uc.current.default_voice).strip(),
                fallback_to_default_voice=defaults.fallback_to_default_voice,
                default_language=defaults.default_language,
                x_vector_only_mode=defaults.x_vector_only_mode,
                temperature=defaults.temperature,
                top_p=defaults.top_p,
                top_k=defaults.top_k,
                repetition_penalty=defaults.repetition_penalty,
                max_new_tokens=target_tokens,
                base_speed=defaults.base_speed,
            )
            saved = await settings_uc.update_generation_settings(updated)
            return (
                saved.fallback_to_default_voice,
                saved.default_language,
                _bool_to_mode(saved.x_vector_only_mode),
                saved.temperature,
                saved.top_p,
                saved.top_k,
                saved.repetition_penalty,
                saved.max_new_tokens,
                saved.base_speed,
                ('<div class="mvs-subtle-caption" style="color: var(--clay-ok);">'
                "Valores recomendados restaurados y guardados"
                "</div>"),
            )

        async def on_test_phrase(
            text: str,
            voice_id: str | None,
            lang: str,
            clone_mode: str,
            temp: float,
            top_p: float,
            top_k: int,
            rep_pen: float,
            max_tokens: int,
            base_speed: float,
        ):
            try:
                res = await synthesize_uc.execute(
                    SynthesizeCommand(
                        text=text,
                        voice_id=voice_id,
                        language_override=lang,
                        x_vector_only_override=_mode_to_bool(clone_mode),
                        temperature_override=float(temp),
                        top_p_override=float(top_p),
                        top_k_override=int(top_k),
                        repetition_penalty_override=float(rep_pen),
                        max_new_tokens_override=int(max_tokens),
                        base_speed_override=float(base_speed),
                    )
                )
                samples, sr = sf.read(io.BytesIO(res.wav_bytes), dtype="int16")
                rtf = res.duration_seconds / max(res.elapsed_ms / 1000.0, 0.01)
                msg = (
                    f'<div class="mvs-subtle-caption">'
                    f"Voz: <code>{html.escape(res.voice_id)}</code> · "
                    f"{res.duration_seconds:.2f} s generados en {res.elapsed_ms} ms "
                    f"({rtf:.1f}x tiempo real · {sr} Hz)"
                    f"</div>"
                )
                top_h, card_h, btn_lbl = _refresh_system_views()
                return (sr, samples), msg, top_h, card_h, btn_lbl
            except DomainError as exc:
                top_h, card_h, btn_lbl = _refresh_system_views()
                err_html = (
                    f'<div class="mvs-signal-banner mvs-signal--err">'
                    f"<span>{html.escape(exc.message)}</span></div>"
                )
                return None, err_html, top_h, card_h, btn_lbl
            except (OSError, RuntimeError, ValueError) as exc:
                top_h, card_h, btn_lbl = _refresh_system_views()
                err_html = (
                    f'<div class="mvs-signal-banner mvs-signal--err">'
                    f"<span>Error inesperado: {html.escape(str(exc))}</span></div>"
                )
                return None, err_html, top_h, card_h, btn_lbl

        def on_inspect_recorded_audio(audio_filepath: str | None) -> str:
            if not audio_filepath:
                return ""
            try:
                data, sr = sf.read(audio_filepath, dtype="float32", always_2d=True)
                if data.size == 0 or sr <= 0:
                    return (
                        '<div class="mvs-signal-banner mvs-signal--err">'
                        "<span>Archivo de audio vacío (0 muestras)</span><span>INVÁLIDO</span></div>"
                    )
                mono = data.mean(axis=1)
                dur = mono.size / sr
                peak = float(np.max(np.abs(mono)))
                if peak < 1e-4:
                    return (
                        f'<div class="mvs-signal-banner mvs-signal--err">'
                        f"<span>Silencio total detectado ({dur:.1f} s a {sr} Hz). Revisa que el micrófono "
                        f"no esté silenciado en el sistema ni seleccionado un dispositivo virtual inactivo.</span>"
                        f"<span>SIN SEÑAL</span></div>"
                    )
                db = 20.0 * float(np.log10(peak))
                if peak < 0.02:
                    return (
                        f'<div class="mvs-signal-banner mvs-signal--warn">'
                        f"<span>Nivel de entrada bajo ({db:.1f} dBFS · {dur:.1f} s). Acércate al micrófono "
                        f"o aumenta la ganancia de entrada.</span>"
                        f"<span>SEÑAL BAJA</span></div>"
                    )
                return (
                    f'<div class="mvs-signal-banner mvs-signal--ok">'
                    f"<span>Muestra verificada: {dur:.1f} s · pico {db:.1f} dBFS · {sr} Hz</span>"
                    f"<span>ÓPTIMA</span></div>"
                )
            except (OSError, RuntimeError, ValueError) as exc:
                return (
                    f'<div class="mvs-signal-banner mvs-signal--err">'
                    f"<span>No se pudo leer el audio: {html.escape(str(exc))}</span></div>"
                )

        async def on_save_voice(
            voice_id: str,
            audio_filepath: str | None,
            transcript: str,
        ):
            try:
                if not audio_filepath:
                    return (
                        ('<div class="mvs-signal-banner mvs-signal--err">'
                        "<span>Selecciona un archivo de audio o graba con el micrófono primero.</span></div>"),
                        gr.update(),
                        gr.update(),
                        gr.update(),
                        *_refresh_system_views(),
                    )
                raw_bytes = Path(audio_filepath).read_bytes()
                profile = await voices_uc.register_voice(
                    voice_id=voice_id,
                    raw_audio_bytes=raw_bytes,
                    transcript=transcript,
                    warm_immediately=True,
                )
                choices = _voice_choices()
                def_voice = settings_uc.current.default_voice or profile.id
                ok_html = (
                    f'<div class="mvs-signal-banner mvs-signal--ok">'
                    f"<span>Voz '{html.escape(profile.id)}' registrada y lista para usar.</span>"
                    f"<span>GUARDADA</span></div>"
                )
                return (
                    ok_html,
                    _format_voices_table(voices_uc, def_voice),
                    gr.update(choices=choices, value=def_voice),
                    gr.update(choices=choices, value=None),
                    *_refresh_system_views(),
                )
            except DomainError as exc:
                return (
                    (f'<div class="mvs-signal-banner mvs-signal--err">'
                    f"<span>{html.escape(exc.message)}</span></div>"),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                    *_refresh_system_views(),
                )

        async def on_delete_voice(voice_to_delete: str | None):
            if not voice_to_delete:
                return (
                    ('<div class="mvs-subtle-caption" style="color: var(--clay-danger);">'
                    "Selecciona primero en el desplegable qué voz deseas eliminar.</div>"),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )
            try:
                await voices_uc.remove_voice(voice_to_delete)
                choices = _voice_choices()
                def_voice = settings_uc.current.default_voice
                selected = def_voice if def_voice in choices else (choices[0] if choices else None)
                return (
                    f'<div class="mvs-subtle-caption">Voz \'{html.escape(voice_to_delete)}\' eliminada del disco.</div>',
                    _format_voices_table(voices_uc, def_voice),
                    gr.update(choices=choices, value=selected),
                    gr.update(choices=choices, value=None),
                )
            except DomainError as exc:
                return (
                    (f'<div class="mvs-signal-banner mvs-signal--err">'
                    f"<span>{html.escape(exc.message)}</span></div>"),
                    gr.update(),
                    gr.update(),
                    gr.update(),
                )

        async def on_hw_mode_changed(mode_label: str):
            mode = _hw_label_to_mode(mode_label)
            saved, _ = await settings_uc.set_hardware_mode(mode)
            rec = settings_uc.recommendation
            top_h, card_h, btn_lbl = _refresh_system_views()
            return (
                gr.update(visible=(mode == "manual")),
                _render_auto_strategy_html(rec, saved.hardware_mode, saved),
                saved.model_id,
                saved.device,
                saved.dtype,
                saved.attn_implementation,
                saved.max_new_tokens,
                top_h,
                card_h,
                btn_lbl,
                ('<div class="mvs-subtle-caption" style="color: var(--clay-ok);">'
                f"Modo {html.escape(mode_label)} aplicado"
                "</div>"),
            )

        async def on_apply_manual_hardware(
            model_id: str,
            device: str,
            dtype: str,
            attn: str,
        ):
            try:
                updated = replace(
                    settings_uc.current,
                    hardware_mode="manual",
                    model_id=model_id.strip(),
                    device=device.strip(),
                    dtype=dtype,
                    attn_implementation=attn,
                )
                saved = await settings_uc.update_generation_settings(updated)
                top_h, card_h, btn_lbl = _refresh_system_views()
                return (
                    _render_auto_strategy_html(settings_uc.recommendation, saved.hardware_mode, saved),
                    top_h,
                    card_h,
                    btn_lbl,
                    ('<div class="mvs-subtle-caption" style="color: var(--clay-ok);">'
                    "Parámetros manuales de motor guardados"
                    "</div>"),
                )
            except DomainError as exc:
                top_h, card_h, btn_lbl = _refresh_system_views()
                return (
                    gr.update(),
                    top_h,
                    card_h,
                    btn_lbl,
                    (f'<div class="mvs-signal-banner mvs-signal--err">'
                    f"<span>{html.escape(exc.message)}</span></div>"),
                )

        async def on_preload_toggled(preload: bool):
            updated = replace(settings_uc.current, preload_on_startup=bool(preload))
            await settings_uc.update_generation_settings(updated)
            return (
                '<div class="mvs-subtle-caption" style="color: var(--clay-ok);">'
                "Preferencia de inicio actualizada"
                "</div>"
            )

        async def on_toggle_vram():
            try:
                if settings_uc.engine_status().loaded:
                    await settings_uc.unload_model_now()
                    note = '<div class="mvs-subtle-caption">Memoria liberada. Se volverá a cargar automáticamente al sintetizar.</div>'
                else:
                    await settings_uc.load_model_now()
                    note = '<div class="mvs-subtle-caption" style="color: var(--clay-ok);">Modelo cargado en memoria y listo.</div>'
                top_h, card_h, btn_lbl = _refresh_system_views()
                return top_h, card_h, btn_lbl, note
            except DomainError as exc:
                top_h, card_h, btn_lbl = _refresh_system_views()
                return (
                    top_h,
                    card_h,
                    btn_lbl,
                    (f'<div class="mvs-signal-banner mvs-signal--err">'
                    f"<span>{html.escape(exc.message)}</span></div>"),
                )

        # =====================================================================
        # CABLEADO DE AUTO-GUARDADO Y EVENTOS
        # =====================================================================
        gen_inputs = [
            voice_dropdown,
            fallback_checkbox,
            language_dropdown,
            clone_mode_radio,
            temp_slider,
            top_p_slider,
            top_k_slider,
            rep_pen_slider,
            max_tokens_slider,
            speed_slider,
        ]
        gen_outputs = [autosave_caption, voices_table]

        for discrete_ctrl in (voice_dropdown, fallback_checkbox, language_dropdown, clone_mode_radio):
            discrete_ctrl.change(fn=on_autosave_generation, inputs=gen_inputs, outputs=gen_outputs)

        for slider_ctrl in (
            speed_slider,
            temp_slider,
            top_p_slider,
            top_k_slider,
            rep_pen_slider,
            max_tokens_slider,
        ):
            slider_ctrl.release(fn=on_autosave_generation, inputs=gen_inputs, outputs=gen_outputs)

        btn_reset_defaults.click(
            fn=on_reset_recommended,
            inputs=[voice_dropdown],
            outputs=[
                fallback_checkbox,
                language_dropdown,
                clone_mode_radio,
                temp_slider,
                top_p_slider,
                top_k_slider,
                rep_pen_slider,
                max_tokens_slider,
                speed_slider,
                autosave_caption,
            ],
        )

        btn_test.click(
            fn=on_test_phrase,
            inputs=[
                test_text,
                voice_dropdown,
                language_dropdown,
                clone_mode_radio,
                temp_slider,
                top_p_slider,
                top_k_slider,
                rep_pen_slider,
                max_tokens_slider,
                speed_slider,
            ],
            outputs=[audio_out, studio_feedback, topbar_html, hw_card_html, btn_toggle_vram],
        )

        new_voice_audio.change(
            fn=on_inspect_recorded_audio,
            inputs=[new_voice_audio],
            outputs=[mic_level_diagnostic],
        )

        btn_save_voice.click(
            fn=on_save_voice,
            inputs=[new_voice_id, new_voice_audio, new_voice_transcript],
            outputs=[
                voice_feedback,
                voices_table,
                voice_dropdown,
                delete_voice_selector,
                topbar_html,
                hw_card_html,
                btn_toggle_vram,
            ],
        )

        btn_delete_voice.click(
            fn=on_delete_voice,
            inputs=[delete_voice_selector],
            outputs=[voice_feedback, voices_table, voice_dropdown, delete_voice_selector],
        )

        hw_mode_radio.change(
            fn=on_hw_mode_changed,
            inputs=[hw_mode_radio],
            outputs=[
                manual_box,
                strategy_summary_html,
                model_dropdown,
                device_dropdown,
                dtype_dropdown,
                attn_dropdown,
                max_tokens_slider,
                topbar_html,
                hw_card_html,
                btn_toggle_vram,
                hw_cfg_feedback,
            ],
        )

        btn_apply_manual.click(
            fn=on_apply_manual_hardware,
            inputs=[model_dropdown, device_dropdown, dtype_dropdown, attn_dropdown],
            outputs=[strategy_summary_html, topbar_html, hw_card_html, btn_toggle_vram, hw_cfg_feedback],
        )

        preload_checkbox.change(
            fn=on_preload_toggled,
            inputs=[preload_checkbox],
            outputs=[hw_cfg_feedback],
        )

        btn_toggle_vram.click(
            fn=on_toggle_vram,
            inputs=[],
            outputs=[topbar_html, hw_card_html, btn_toggle_vram, hw_mem_feedback],
        )

    return demo
