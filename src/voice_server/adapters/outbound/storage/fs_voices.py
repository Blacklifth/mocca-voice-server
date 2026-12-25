"""Repositorio de voces en sistema de archivos (`voices/<id>.wav` + `voices/<id>.txt`)."""

from __future__ import annotations

import os
from pathlib import Path

from voice_server.domain.exceptions import InvalidParameterError
from voice_server.domain.models import VoiceProfile, validate_voice_id


class FileSystemVoiceRepository:
    """Auto-descubre y persiste pares `.wav` + `.txt` en la carpeta `voices/`."""

    def __init__(self, voices_dir: Path) -> None:
        self._dir = voices_dir
        self._dir.mkdir(parents=True, exist_ok=True)

    def _safe_paths(self, voice_id: str) -> tuple[str, Path, Path]:
        cleaned = validate_voice_id(voice_id)
        root = self._dir.resolve()
        wav_path = (root / f"{cleaned}.wav").resolve()
        txt_path = (root / f"{cleaned}.txt").resolve()
        if wav_path.parent != root or txt_path.parent != root:
            raise InvalidParameterError("Ruta de voz fuera del directorio permitido.")
        return cleaned, wav_path, txt_path

    def _build_profile(self, voice_id: str, wav_path: Path, txt_path: Path) -> VoiceProfile:
        transcript = ""
        txt_mtime = 0
        if txt_path.exists():
            transcript = txt_path.read_text(encoding="utf-8", errors="replace").strip()
            txt_mtime = txt_path.stat().st_mtime_ns
        wav_mtime = wav_path.stat().st_mtime_ns
        return VoiceProfile(
            id=voice_id,
            audio_path=wav_path,
            transcript=transcript,
            mtime_ns=max(wav_mtime, txt_mtime),
        )

    def list_voices(self) -> list[VoiceProfile]:
        if not self._dir.exists():
            return []
        profiles: list[VoiceProfile] = []
        for wav_file in sorted(self._dir.glob("*.wav"), key=lambda p: p.stem.lower()):
            stem = wav_file.stem
            try:
                validate_voice_id(stem)
            except InvalidParameterError:
                continue
            txt_file = wav_file.with_suffix(".txt")
            profiles.append(self._build_profile(stem, wav_file.resolve(), txt_file.resolve()))
        return profiles

    def get_voice(self, voice_id: str) -> VoiceProfile | None:
        cleaned, wav_path, txt_path = self._safe_paths(voice_id)
        if not wav_path.exists():
            return None
        return self._build_profile(cleaned, wav_path, txt_path)

    def save_voice(self, voice_id: str, wav_bytes: bytes, transcript: str) -> VoiceProfile:
        self._dir.mkdir(parents=True, exist_ok=True)
        cleaned, wav_path, txt_path = self._safe_paths(voice_id)

        tmp_wav = wav_path.with_suffix(".wav.tmp")
        tmp_wav.write_bytes(wav_bytes)
        os.replace(tmp_wav, wav_path)

        cleaned_text = transcript.strip()
        if cleaned_text:
            tmp_txt = txt_path.with_suffix(".txt.tmp")
            tmp_txt.write_text(cleaned_text, encoding="utf-8")
            os.replace(tmp_txt, txt_path)
        elif txt_path.exists():
            txt_path.unlink()

        return self._build_profile(cleaned, wav_path, txt_path)

    def delete_voice(self, voice_id: str) -> bool:
        _, wav_path, txt_path = self._safe_paths(voice_id)
        existed = wav_path.exists()
        if wav_path.exists():
            wav_path.unlink()
        if txt_path.exists():
            txt_path.unlink()
        return existed
