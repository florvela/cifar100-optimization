"""Cuánto ocupa el baseline en disco y en memoria, en float32."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from cifar100_opt.rutas import ONNX, PTH, exigir


def _bytes_tensores(tensores) -> int:
    return int(sum(t.numel() * t.element_size() for t in tensores if torch.is_tensor(t)))


def medir_tamano(modelo: nn.Module, ruta_pth: Path | None = None, ruta_onnx: Path | None = None) -> dict:
    ruta_pth = exigir(ruta_pth or PTH, "el .pth baseline")
    ruta_onnx = exigir(ruta_onnx or ONNX, "el .onnx baseline")
    estado = modelo.state_dict()
    return {
        "pth_bytes": ruta_pth.stat().st_size,
        "onnx_bytes": ruta_onnx.stat().st_size,
        "state_dict_bytes": _bytes_tensores(estado.values()),
        "parametros_bytes_float32": _bytes_tensores(modelo.parameters()),
        "buffers_bytes_float32": _bytes_tensores(modelo.buffers()),
    }
