"""Tiempo de una inferencia float32, sin AMP ni otro layout de memoria."""

from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn


def _sincronizar(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        torch.mps.synchronize()


def medir_latencia(
    modelo: nn.Module,
    device: str = "cpu",
    batch: int = 1,
    warmup: int = 20,
    repeticiones: int = 100,
) -> dict:
    dispositivo = torch.device(device)
    modelo.to(dispositivo).eval()
    entrada = torch.randn(batch, 3, 32, 32, device=dispositivo)

    with torch.inference_mode():
        for _ in range(warmup):
            modelo(entrada)
        _sincronizar(dispositivo)

        muestras_ms = []
        for _ in range(repeticiones):
            _sincronizar(dispositivo)
            inicio = time.perf_counter()
            modelo(entrada)
            _sincronizar(dispositivo)
            muestras_ms.append((time.perf_counter() - inicio) * 1000)

        _sincronizar(dispositivo)
        inicio = time.perf_counter()
        for _ in range(repeticiones):
            modelo(entrada)
        _sincronizar(dispositivo)
        media_bucle_ms = (time.perf_counter() - inicio) * 1000 / repeticiones

    modelo.to("cpu")
    muestras = np.asarray(muestras_ms, dtype=np.float64)
    return {
        "device": str(dispositivo),
        "batch": batch,
        "warmup": warmup,
        "repeticiones": repeticiones,
        "precision": "float32",
        "layout": "NCHW",
        "ms_media_bucle": float(media_bucle_ms),
        "ms_por_imagen": float(media_bucle_ms / batch),
        "imagenes_por_segundo": float(1000 * batch / media_bucle_ms),
        "ms_media": float(muestras.mean()),
        "ms_mediana": float(np.median(muestras)),
        "ms_std": float(muestras.std()),
        "ms_min": float(muestras.min()),
        "ms_p95": float(np.percentile(muestras, 95)),
        "ms_max": float(muestras.max()),
    }
