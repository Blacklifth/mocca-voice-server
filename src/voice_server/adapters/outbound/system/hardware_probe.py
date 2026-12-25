"""Auto-detección universal de hardware (CUDA, Apple MPS o CPU + RAM física del sistema)."""

from __future__ import annotations

import ctypes
import os
import platform

from voice_server.domain.models import DetectedHardware


def _detect_system_ram_gb() -> float:
    """Obtiene la RAM total del sistema en GB usando solo la librería estándar."""
    if os.name == "nt":
        class _MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return round(stat.ullTotalPhys / (1024**3), 1)
    else:
        try:
            pages = os.sysconf("SC_PHYS_PAGES")
            page_size = os.sysconf("SC_PAGE_SIZE")
            if pages > 0 and page_size > 0:
                return round((pages * page_size) / (1024**3), 1)
        except (AttributeError, OSError, ValueError):
            pass
    return 8.0


class SystemHardwareProbe:
    """Implementa `HardwareProbePort` detectando capacidades reales de GPU/MPS/CPU."""

    def detect(self) -> DetectedHardware:
        ram_gb = _detect_system_ram_gb()

        try:
            import torch

            if torch.cuda.is_available() and torch.cuda.device_count() > 0:
                props = torch.cuda.get_device_properties(0)
                vram_mb = round(props.total_memory / (1024 * 1024), 1)
                cc = torch.cuda.get_device_capability(0)
                return DetectedHardware(
                    accelerator="cuda",
                    device_id="cuda:0",
                    device_name=torch.cuda.get_device_name(0),
                    vram_total_mb=vram_mb,
                    system_ram_gb=ram_gb,
                    compute_capability=(int(cc[0]), int(cc[1])),
                )

            mps_backend = getattr(torch.backends, "mps", None)
            if mps_backend is not None and mps_backend.is_available():
                return DetectedHardware(
                    accelerator="mps",
                    device_id="mps",
                    device_name="Apple Silicon GPU (Metal)",
                    vram_total_mb=0.0,
                    system_ram_gb=ram_gb,
                    compute_capability=None,
                )
        except ImportError:
            pass

        cpu_label = platform.processor().strip() or f"CPU ({os.cpu_count() or 1} hilos)"
        return DetectedHardware(
            accelerator="cpu",
            device_id="cpu",
            device_name=cpu_label,
            vram_total_mb=0.0,
            system_ram_gb=ram_gb,
            compute_capability=None,
        )
