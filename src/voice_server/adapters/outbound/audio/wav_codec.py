"""Códec WAV + Time-Stretch WSOLA (preserva el tono agudo seiyuu al cambiar la velocidad)."""

from __future__ import annotations

import io

import numpy as np
import soundfile as sf

from voice_server.domain.exceptions import InvalidParameterError
from voice_server.domain.models import RawWaveform


def wsola_time_stretch(samples: np.ndarray, sample_rate: int, speed: float) -> np.ndarray:
    """Estira o comprime la duración de la voz humana sin alterar su tono (pitch).

    Usa WSOLA (Waveform Similarity Overlap-Add) con ventanas Hann de ~25 ms,
    ideal para voz monofónica porque evita tanto el efecto 'ardilla' del resampleo
    como el timbre metálico de un phase-vocoder FFT.
    """
    if abs(speed - 1.0) <= 0.01 or samples.size == 0:
        return samples

    win_len = max(128, round(sample_rate * 0.025))
    if win_len % 2 != 0:
        win_len += 1
    if samples.size < win_len * 2:
        return samples

    hop_s = win_len // 2
    hop_a = max(1, round(hop_s * speed))
    delta = win_len // 4

    window = np.hanning(win_len).astype(np.float32)
    est_out_len = int(np.ceil(samples.size / speed)) + win_len * 2
    out = np.zeros(est_out_len, dtype=np.float32)
    norm = np.zeros(est_out_len, dtype=np.float32)

    in_pos = 0
    out_pos = 0
    n_in = samples.size

    # Primer frame directo
    out[:win_len] += samples[:win_len] * window
    norm[:win_len] += window
    natural_next = hop_s
    in_pos = hop_a
    out_pos = hop_s

    while in_pos + win_len < n_in and out_pos + win_len < est_out_len:
        # Plantilla esperada (continuación natural del frame anterior)
        if natural_next + hop_s <= n_in:
            target = samples[natural_next : natural_next + hop_s]
            search_start = max(0, in_pos - delta)
            search_end = min(n_in - win_len, in_pos + delta)

            best_pos = in_pos
            if search_end > search_start and target.size == hop_s:
                # Correlación cruzada rápida sobre candidatos cada 2 samples
                step = 2
                best_corr = -1e30
                t_norm = float(np.dot(target, target)) + 1e-8
                for cand in range(search_start, search_end + 1, step):
                    seg = samples[cand : cand + hop_s]
                    denom = np.sqrt(t_norm * (float(np.dot(seg, seg)) + 1e-8))
                    corr = float(np.dot(target, seg)) / denom
                    if corr > best_corr:
                        best_corr = corr
                        best_pos = cand
        else:
            best_pos = in_pos

        frame = samples[best_pos : best_pos + win_len]
        out[out_pos : out_pos + win_len] += frame * window
        norm[out_pos : out_pos + win_len] += window

        natural_next = best_pos + hop_s
        in_pos += hop_a
        out_pos += hop_s

    used_len = out_pos + hop_s
    valid = norm[:used_len] > 1e-4
    result = np.zeros(used_len, dtype=np.float32)
    result[valid] = out[:used_len][valid] / norm[:used_len][valid]
    return result


class SoundFileWavCodec:
    """Implementación de `AudioCodecPort` basada en NumPy + libsndfile."""

    def encode_wav(self, waveform: RawWaveform, speed: float = 1.0) -> tuple[bytes, float]:
        if waveform.sample_rate <= 0:
            raise InvalidParameterError("sample_rate inválido.")
        samples = np.frombuffer(waveform.pcm_f32_le, dtype="<f4").copy()
        if abs(speed - 1.0) > 0.01:
            samples = wsola_time_stretch(samples, waveform.sample_rate, speed)

        samples = np.clip(samples, -1.0, 1.0)
        duration = float(samples.size) / float(waveform.sample_rate)

        buf = io.BytesIO()
        sf.write(buf, samples, waveform.sample_rate, format="WAV", subtype="PCM_16")
        return buf.getvalue(), duration

    def normalize_reference_wav(self, raw_audio_bytes: bytes) -> bytes:
        """Limpia un audio de referencia: convierte a mono, recorta silencio muerto y normaliza."""
        try:
            data, sr = sf.read(io.BytesIO(raw_audio_bytes), dtype="float32", always_2d=True)
        except Exception as exc:
            raise InvalidParameterError(
                "No se pudo leer el archivo de audio. Sube un WAV, FLAC u OGG válido."
            ) from exc

        if data.size == 0 or sr <= 0:
            raise InvalidParameterError("El archivo de audio está vacío.")

        mono = data.mean(axis=1).astype(np.float32)
        duration = mono.size / sr
        if duration < 1.0:
            raise InvalidParameterError(
                "La muestra de voz es demasiado corta (< 1 s). Graba entre 5 y 12 segundos."
            )
        if duration > 45.0:
            raise InvalidParameterError(
                "La muestra de voz supera los 45 segundos. Para clonación óptima usa entre 5 y 15 segundos."
            )

        # Recorte suave de silencios extremos al inicio y final (< -45 dBFS) dejando 80 ms de aire
        threshold = 10 ** (-45.0 / 20.0)
        active = np.flatnonzero(np.abs(mono) > threshold)
        if active.size > 0:
            pad = int(sr * 0.08)
            start = max(0, int(active[0]) - pad)
            end = min(mono.size, int(active[-1]) + pad)
            mono = mono[start:end]

        peak = float(np.max(np.abs(mono)))
        if peak < 1e-3:
            raise InvalidParameterError(
                "El audio grabado está en silencio (nivel máximo ~0.000). "
                "Verifica que tu micrófono no esté silenciado en Windows o con la tecla Mute del teclado "
                "y elige el micrófono correcto en el selector del navegador."
            )

        # Normaliza pico a -1 dBFS (~0.891) para darle nivel limpio y consistente al clonador
        mono = mono * (0.891 / peak)

        mono = np.clip(mono, -1.0, 1.0)
        out = io.BytesIO()
        sf.write(out, mono, sr, format="WAV", subtype="PCM_16")
        return out.getvalue()
