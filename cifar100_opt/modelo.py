"""Carga la ResNet-56 baseline, sin modificar los pesos."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from cifar100_opt.rutas import PTH, asegurar_tp_en_path, exigir


def cargar_baseline(ruta: Path | None = None) -> tuple[nn.Module, dict]:
    """Devuelve el modelo en eval, en CPU, y la cfg con la que fue construido."""
    asegurar_tp_en_path()
    from modelos import CONFIGS, construir

    ruta = exigir(ruta or PTH, "el checkpoint baseline")
    checkpoint = torch.load(ruta, map_location="cpu", weights_only=False)
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        cfg = checkpoint.get("cfg", CONFIGS["resnet56"])
        estado = checkpoint["state_dict"]
    else:
        cfg = CONFIGS["resnet56"]
        estado = checkpoint

    modelo = construir(cfg)
    modelo.load_state_dict(estado)
    modelo.eval()
    for parametro in modelo.parameters():
        parametro.requires_grad_(False)
    return modelo, cfg
