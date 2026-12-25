"""Tests del normalizador de texto TTS (clima, tablas, separadores, LaTeX) y tope dinámico de tokens."""

from __future__ import annotations

from voice_server.domain.text_normalizer import (
    estimate_max_tokens_for_text,
    normalize_text_for_tts,
)


def test_normalizes_weather_symbols_degrees_and_trailing_colon() -> None:
    raw_1 = "🌦️ Hoy en Santiago es un día fresco y nublado: máxima ~24°C, mínima 16°C."
    norm_1 = normalize_text_for_tts(raw_1, language="Spanish")
    assert (
        norm_1 == "Hoy en Santiago es un día fresco y nublado: máxima unos 24 grados, mínima 16 grados."
    )

    raw_2 = "Ojo con esto, porque la Navidad cambia radical:"
    norm_2 = normalize_text_for_tts(raw_2, language="Spanish")
    # El ':' final debe cerrarse como '.' para que Qwen3-TTS emita EOS y no genere 64 s de ruido
    assert norm_2 == "Ojo con esto, porque la Navidad cambia radical."

    raw_3 = "La DMC además avisó tormentas eléctricas y ~40 mm en el Biobío para hoy"
    norm_3 = normalize_text_for_tts(raw_3, language="Spanish")
    assert (
        norm_3
        == "La DMC además avisó tormentas eléctricas y unos 40 milímetros en el Biobío para hoy."
    )


def test_markdown_table_rows_gain_prosodic_pauses_and_dividers_are_skipped() -> None:
    # 1. Separador crudo con pipes y alineaciones Markdown
    assert normalize_text_for_tts("| :--- | :---: | ---: |", language="Spanish") == ""

    # 2. Separador ya sin pipes (tal como lo envía actualmente speechText.ts en Mocca)
    assert normalize_text_for_tts(":--- :---: :---:", language="Spanish") == ""
    assert normalize_text_for_tts("--- --- ---", language="Spanish") == ""

    # 3. Fila individual con celdas vacías intermedias y unidades
    row = "| Concepción |  | ~35 mm | >= 80% |"
    assert (
        normalize_text_for_tts(row, language="Spanish")
        == "Concepción, unos 35 milímetros, mayor o igual a 80 por ciento."
    )

    # 4. Tabla completa multilínea (ej. pegada en Gradio Studio o cliente OpenAI directo)
    full_table = (
        "| Ciudad | Jueves 24 | Viernes 25 |\n"
        "| :--- | :---: | :---: |\n"
        "| Santiago | ~29°C | 27°C |\n"
        "| Lebu | Lluvia | ~45 mm |"
    )
    assert normalize_text_for_tts(full_table, language="Spanish") == (
        "Ciudad, Jueves 24, Viernes 25. "
        "Santiago, unos 29 grados, 27 grados. "
        "Lebu, Lluvia, unos 45 milímetros."
    )


def test_ascii_and_unicode_box_tables_and_unpronounceable_inputs() -> None:
    box_table = (
        "┌──────────┬────────┐\n"
        "│ Región   │ Alerta │\n"
        "├──────────┼────────┤\n"
        "│ Coquimbo │ 34°C   │\n"
        "└──────────┴────────┘"
    )
    assert (
        normalize_text_for_tts(box_table, language="Spanish")
        == "Región, Alerta. Coquimbo, 34 grados."
    )

    # Emojis sueltos, bordes aislados o puntuación sin letras ni números -> cadena vacía ""
    assert normalize_text_for_tts("🫠✨", language="Spanish") == ""
    assert normalize_text_for_tts("┌────────┬────────┐", language="Spanish") == ""
    assert normalize_text_for_tts("???", language="Spanish") == ""


def test_latex_arrows_and_negative_temperatures() -> None:
    raw = r"Variación térmica: $-3°C$ -> $\frac{1}{2}$ ± 5%."
    assert (
        normalize_text_for_tts(raw, language="Spanish")
        == "Variación térmica: menos 3 grados, 1 sobre 2 más menos 5 por ciento."
    )


def test_dynamic_token_cap_prevents_64s_runaway_on_short_sentences() -> None:
    short_norm = normalize_text_for_tts("Viernes 25: 27°C.", language="Spanish")
    cap = estimate_max_tokens_for_text(short_norm, configured_max_tokens=768)
    # Jamás debe permitir los 768 tokens (64 s) en una frase de ~30 caracteres
    assert 108 <= cap < 240

    long_paragraph = "Esta es una oración extensa. " * 20
    cap_long = estimate_max_tokens_for_text(long_paragraph, configured_max_tokens=768)
    assert cap_long == 768
