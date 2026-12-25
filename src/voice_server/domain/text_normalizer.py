"""Normalización pura de texto para TTS y tope dinámico de tokens contra bucles sin EOS.

Por qué es crítico en modelos autorregresivos como Qwen3-TTS (12 Hz):
1. Símbolos como `~24°C`, `%`, `mm` o encabezados que terminan en dos puntos (`:`) sin punto
   final hacen que el decodificador pierda la señal prosódica de cierre y no emita el token
   `EOS`, quedándose generando ruido o balbuceos hasta agotar `max_new_tokens` (64 s -> timeout
   de 30 s en Mocca -> caída temporal a la voz robótica del navegador).
2. Las tablas Markdown (`| Col | Col |` y separadores `:--- :---:`), bordes ASCII/Unicode y
   bloques técnicos requieren convertirse en pausas prosódicas naturales (comas y puntos por fila)
   o descartarse limpiamente cuando no contienen ningún carácter alfanumérico pronunciable.
3. `estimate_max_tokens_for_text` acota `max_new_tokens` de forma proporcional a la longitud
   real del texto ya normalizado (con 3x de holgura para habla pausada), impidiendo que una
   frase corta pueda jamás colgarse durante 25-30 segundos.
"""

from __future__ import annotations

import re

# Pictogramas/emojis, selectores de variación y caracteres de control invisibles
_EMOJI_AND_CTRL_RE = re.compile(
    r"[\U0001F1E6-\U0001F1FF\U0001F300-\U0001FAFF\u2600-\u27BF\uFE0E\uFE0F\u200B-\u200D]"
)

# Líneas de apertura/cierre de bloques de código cercados (```python, ~~~, etc.)
_CODE_FENCE_LINE_RE = re.compile(r"^\s*(?:`{3,}|~{3,})[\w\-+#.]*\s*$")

# Filas divisorias de tablas Markdown (con pipes crudos o ya sin pipes como envía speechText.ts)
# Cubre: "| :--- | :---: | ---: |", "|---|---|", ":--- :---: :---:", "--- ---", "=== ==="
_TABLE_DIVIDER_WITH_PIPES_RE = re.compile(
    r"^\s*\|?(?:\s*:?[-=]{2,}:?\s*\|)+\s*(?::?[-=]{2,}:?\s*\|?)?\s*$"
)
_TABLE_DIVIDER_STRIPPED_RE = re.compile(r"^\s*(?::?[-=]{2,}:?(?:\s+|$))+$")

# Líneas compuestas únicamente por bordes de tablas ASCII / Box-Drawing Unicode (+---+---+, ┌───┬───┐)
_BOX_BORDER_LINE_RE = re.compile(r"^[\s+\-=:|│┃║\u2500-\u257F]+$")

# Caracteres verticales de tablas Unicode que equivalen a separadores de celda '|'
_UNICODE_CELL_PIPES_RE = re.compile(r"[│┃║]")
# Resto de trazos horizontales/esquinas Box-Drawing y bloques geométricos
_BOX_DRAWING_CHARS_RE = re.compile(r"[\u2500-\u259F]+")

# Markdown residual para clientes OpenAI que envían texto crudo sin limpiar
_MD_LINK_RE = re.compile(r"!?\[([^\]]*)\]\([^)]*\)")
_MD_URL_RE = re.compile(r"https?://\S+")
_MD_HEADING_OR_QUOTE_RE = re.compile(r"^\s*(?:#{1,6}\s+|>\s?)")
_MD_BULLET_RE = re.compile(r"^\s*[-*+]\s+")
_MD_DECOR_RE = re.compile(r"[*#`_]+")

# LaTeX simple ($...$, $$...$$, \frac{a}{b}, \text{...})
_LATEX_DISPLAY_RE = re.compile(r"\$\$([^$]+)\$\$")
_LATEX_INLINE_RE = re.compile(r"(?<!\w)\$([^$\n]+)\$(?!\w)")
_LATEX_FRAC_RE = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_LATEX_TEXT_CMD_RE = re.compile(r"\\(?:text|mathrm|mathbf|mathit)\s*\{([^{}]*)\}")

# Operadores de comparación, flechas y símbolos matemáticos frecuentes en tablas y resúmenes
_ARROW_RE = re.compile(r"\s*(?:=>|->|⟶|→)\s*")
_ES_GE_RE = re.compile(r"(?:>=|≥|\\geq\b|\\ge\b)")
_ES_LE_RE = re.compile(r"(?:<=|≤|\\leq\b|\\le\b)")
_ES_NE_RE = re.compile(r"(?:!==|!=|≠|\\neq\b)")
_ES_PLUS_MINUS_RE = re.compile(r"(?:±|\\pm\b)")
_ES_APPROX_CMD_RE = re.compile(r"(?:≈|\\approx\b)")

# Patrones numéricos y unidades frecuentes en español que confunden al tokenizador acústico
_ES_APPROX_NUM_RE = re.compile(r"~\s*(-?\d+)")
_ES_NEG_DEG_C_RE = re.compile(r"(?<!\w)-(\d+(?:[.,]\d+)?)\s*[°º]\s*[cC]\b")
_ES_DEG_C_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*[°º]\s*[cC]\b")
_ES_DEG_F_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*[°º]\s*[fF]\b")
_ES_DEG_ONLY_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*[°º]")
_ES_PERCENT_RE = re.compile(r"(\d+(?:[.,]\d+)?)\s*%")
_ES_UNIT_MM_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*mm\b", re.IGNORECASE)
_ES_UNIT_CM_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*cm\b", re.IGNORECASE)
_ES_UNIT_KMH_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*km/h\b", re.IGNORECASE)
_ES_UNIT_KM_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*km\b", re.IGNORECASE)
_ES_UNIT_KG_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*kg\b", re.IGNORECASE)
_ES_UNIT_MS_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*m/s\b", re.IGNORECASE)

_OUTER_PIPES_RE = re.compile(r"^\s*\|\s*|\s*\|\s*$")
_INNER_PIPES_RE = re.compile(r"\s*\|\s*")
_REPEATED_COMMA_RE = re.compile(r"(?:,\s*){2,}")
_LEADING_PUNCT_RE = re.compile(r"^[,;:\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,;!?])")
_TRAILING_WEAK_PUNCT_RE = re.compile(r"[,:;—–\-]+$")
_TERMINAL_PUNCT = (".", "!", "?", "…")

# A 12 Hz, 1 segundo de voz = 12 tokens. El español hablado ronda 12-16 caracteres/s (~0.9 tokens/carácter).
# Dar 2.4 tokens por carácter + 64 tokens fijos (~5.3 s extra) ofrece ~3x de margen seguro sobre la
# duración real sin permitir bucles infinitos de 64 segundos en frases cortas.
_TOKENS_PER_CHAR = 2.4
_BASE_SAFETY_TOKENS = 64
_MIN_DYNAMIC_TOKENS = 108  # ~9 segundos mínimos garantizados incluso para "Hola."


def _preprocess_structural_lines(text: str) -> str:
    """Filtra divisores de tabla/código y convierte filas `| col1 | col2 |` en frases con pausas."""
    processed_lines: list[str] = []

    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not stripped:
            continue
        if _CODE_FENCE_LINE_RE.match(stripped):
            continue
        if _TABLE_DIVIDER_WITH_PIPES_RE.match(stripped):
            continue
        if _TABLE_DIVIDER_STRIPPED_RE.match(stripped):
            continue
        if _BOX_BORDER_LINE_RE.match(stripped):
            continue

        line = _UNICODE_CELL_PIPES_RE.sub("|", stripped)
        is_table_row = "|" in line

        if is_table_row:
            line = _OUTER_PIPES_RE.sub("", line)
            line = _INNER_PIPES_RE.sub(", ", line)
        else:
            line = _MD_HEADING_OR_QUOTE_RE.sub("", line)
            line = _MD_BULLET_RE.sub("", line)

        line = _BOX_DRAWING_CHARS_RE.sub(" ", line).strip()
        if not line:
            continue

        # Si proviene de una fila de tabla y no trae cierre de frase, cerramos la fila con punto
        # para que al leer varias filas seguidas la voz separe claramente cada registro.
        if is_table_row and not line.endswith(
            (".", "!", "?", "…", ":", ";")
        ):
            line = f"{line}."

        processed_lines.append(line)

    return " ".join(processed_lines)


def normalize_text_for_tts(text: str, language: str = "Spanish") -> str:
    """Limpia tablas/símbolos, expande unidades y garantiza puntuación final; devuelve '' si no hay voz."""
    out = _preprocess_structural_lines(text)
    if not out:
        return ""

    out = _MD_LINK_RE.sub(r"\1", out)
    out = _MD_URL_RE.sub("", out)
    out = _EMOJI_AND_CTRL_RE.sub(" ", out)

    # Limpieza suave de LaTeX frecuente sin alterar cifras ni precios normales
    out = _LATEX_DISPLAY_RE.sub(r" \1 ", out)
    out = _LATEX_INLINE_RE.sub(r" \1 ", out)
    out = _LATEX_TEXT_CMD_RE.sub(r"\1", out)
    if language.lower() in ("spanish", "auto"):
        out = _LATEX_FRAC_RE.sub(r"\1 sobre \2", out)
    else:
        out = _LATEX_FRAC_RE.sub(r"\1 / \2", out)

    out = _MD_DECOR_RE.sub("", out)
    out = _ARROW_RE.sub(", ", out)

    if language.lower() in ("spanish", "auto"):
        out = _ES_GE_RE.sub(" mayor o igual a ", out)
        out = _ES_LE_RE.sub(" menor o igual a ", out)
        out = _ES_NE_RE.sub(" distinto de ", out)
        out = _ES_PLUS_MINUS_RE.sub(" más menos ", out)
        out = _ES_APPROX_CMD_RE.sub(" aproximadamente ", out)
        out = _ES_APPROX_NUM_RE.sub(r"unos \1", out)
        out = _ES_NEG_DEG_C_RE.sub(r"menos \1 grados", out)
        out = _ES_DEG_C_RE.sub(r"\1 grados", out)
        out = _ES_DEG_F_RE.sub(r"\1 grados Fahrenheit", out)
        out = _ES_DEG_ONLY_RE.sub(r"\1 grados", out)
        out = _ES_PERCENT_RE.sub(r"\1 por ciento", out)
        out = _ES_UNIT_MM_RE.sub(r"\1 milímetros", out)
        out = _ES_UNIT_CM_RE.sub(r"\1 centímetros", out)
        out = _ES_UNIT_KMH_RE.sub(r"\1 kilómetros por hora", out)
        out = _ES_UNIT_KM_RE.sub(r"\1 kilómetros", out)
        out = _ES_UNIT_KG_RE.sub(r"\1 kilogramos", out)
        out = _ES_UNIT_MS_RE.sub(r"\1 metros por segundo", out)

    # Limpiar tildes sueltas (~), llaves LaTeX residuales o barras verticales rezagadas
    out = out.replace("~", " ").replace("{", " ").replace("}", " ").replace("|", ", ")
    out = _MULTI_SPACE_RE.sub(" ", out).strip()
    out = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", out)
    out = _REPEATED_COMMA_RE.sub(", ", out)
    out = _LEADING_PUNCT_RE.sub("", out).strip()

    # Si tras limpiar no queda ni una sola letra ni dígito pronunciable (ej. "---", ":---:", "???"),
    # devolvemos "" para que el caso de uso omita la GPU sin romper la reproducción de Mocca.
    if not out or not any(ch.isalnum() for ch in out):
        return ""

    # Si termina en ':' o ';' o ',' (ej. "la Navidad cambia radical:"), cerramos con punto '.'
    # para que Qwen3-TTS reciba señal inequívoca de final de enunciado y emita EOS.
    out = _TRAILING_WEAK_PUNCT_RE.sub(".", out).strip()
    # Si termina con comilla o paréntesis tras quitar puntuación débil, verificar cierre real
    stripped_closers = out.rstrip("\"'»”’)]")
    if stripped_closers and not stripped_closers.endswith(_TERMINAL_PUNCT):
        out = f"{out}."

    return out


def estimate_max_tokens_for_text(normalized_text: str, configured_max_tokens: int) -> int:
    """Calcula un techo dinámico de tokens proporcional al texto respetando el límite del usuario."""
    digits_count = sum(1 for ch in normalized_text if ch.isdigit())
    # Cada dígito puede expandirse al pronunciarse ("29" -> "veintinueve", ~6 caracteres extra por dígito)
    effective_chars = len(normalized_text) + digits_count * 6
    proportional = round(effective_chars * _TOKENS_PER_CHAR) + _BASE_SAFETY_TOKENS
    bounded = max(_MIN_DYNAMIC_TOKENS, proportional)
    return min(int(configured_max_tokens), bounded)
