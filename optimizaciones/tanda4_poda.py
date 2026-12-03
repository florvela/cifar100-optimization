"""Poda de canales de la ResNet-56 del baseline.

La profundidad no cambia: siguen siendo 9 bloques por etapa. Se eligen
los canales de mayor norma L1 y se copian esos filtros. El pico baja
porque la etapa de 32×32 queda con menos canales de salida.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from cifar100_opt.modelo import cargar_baseline
from cifar100_opt.rutas import asegurar_tp_en_path

ANCHO_BASE = (16, 32, 64)
BLOQUES_POR_ETAPA = 9


def _l1_salida(conv: nn.Conv2d) -> torch.Tensor:
    return conv.weight.detach().abs().sum(dim=(1, 2, 3))


def _elegir(importancia: torch.Tensor, quedar: int) -> torch.Tensor:
    if quedar > importancia.numel():
        raise ValueError(f"no se pueden dejar {quedar} canales de {importancia.numel()}")
    return torch.topk(importancia, quedar).indices.sort().values


def _copiar_conv(origen: nn.Conv2d, destino: nn.Conv2d, salida: torch.Tensor, entrada: torch.Tensor | None) -> None:
    peso = origen.weight.detach()
    if entrada is None:
        destino.weight.copy_(peso[salida])
    else:
        destino.weight.copy_(peso[salida][:, entrada])


def _copiar_bn(origen: nn.BatchNorm2d, destino: nn.BatchNorm2d, canales: torch.Tensor) -> None:
    destino.weight.copy_(origen.weight.detach()[canales])
    destino.bias.copy_(origen.bias.detach()[canales])
    destino.running_mean.copy_(origen.running_mean.detach()[canales])
    destino.running_var.copy_(origen.running_var.detach()[canales])
    destino.num_batches_tracked.copy_(origen.num_batches_tracked)


def _indices(baseline: nn.Module, anchos: tuple[int, int, int]) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a, b, c = anchos
    bloques = list(baseline.features[1:])
    etapa1, etapa2, etapa3 = bloques[0:9], bloques[9:18], bloques[18:27]
    stem = _l1_salida(baseline.features[0][0])
    for bloque in etapa1:
        stem = stem + _l1_salida(bloque.c2[0])
    media = sum((_l1_salida(bloque.c2[0]) for bloque in etapa2), torch.zeros(ANCHO_BASE[1]))
    final = sum((_l1_salida(bloque.c2[0]) for bloque in etapa3), baseline.fc.weight.detach().abs().sum(0))
    return _elegir(stem, a), _elegir(media, b), _elegir(final, c)


def _copiar_bloque(origen, destino, entrada: torch.Tensor, salida: torch.Tensor) -> None:
    _copiar_conv(origen.c1[0], destino.c1[0], salida, entrada)
    _copiar_bn(origen.c1[1], destino.c1[1], salida)
    _copiar_conv(origen.c2[0], destino.c2[0], salida, salida)
    _copiar_bn(origen.c2[1], destino.c2[1], salida)
    if origen.atajo is None and destino.atajo is not None:
        raise RuntimeError("la poda cambió la forma del atajo")
    if origen.atajo is not None:
        _copiar_conv(origen.atajo[0], destino.atajo[0], salida, entrada)
        _copiar_bn(origen.atajo[1], destino.atajo[1], salida)


def recortar(anchos: tuple[int, int, int]) -> tuple[nn.Module, dict]:
    """Arma la misma ResNet-56 con menos canales y le copia los filtros."""
    if len(anchos) != 3 or any(nuevo > base for nuevo, base in zip(anchos, ANCHO_BASE)):
        raise ValueError(f"los anchos {anchos} tienen que ser menores o iguales a {ANCHO_BASE}")
    asegurar_tp_en_path()
    from modelos import construir, resnet_cifar

    baseline, _ = cargar_baseline()
    baseline.eval()
    idx1, idx2, idx3 = _indices(baseline, anchos)
    destino = construir(resnet_cifar(BLOQUES_POR_ETAPA, anchos))
    with torch.no_grad():
        for parametro in destino.parameters():
            parametro.fill_(float("nan"))
        _copiar_conv(baseline.features[0][0], destino.features[0][0], idx1, None)
        _copiar_bn(baseline.features[0][1], destino.features[0][1], idx1)
        origen_bloques = list(baseline.features[1:])
        destino_bloques = list(destino.features[1:])
        if len(origen_bloques) != 27 or len(destino_bloques) != 27:
            raise RuntimeError("la ResNet-56 debería tener 27 bloques")
        entradas = [idx1] * 9 + [idx1] + [idx2] * 8 + [idx2] + [idx3] * 8
        salidas = [idx1] * 9 + [idx2] * 9 + [idx3] * 9
        for origen, nuevo, entrada, salida in zip(origen_bloques, destino_bloques, entradas, salidas):
            _copiar_bloque(origen, nuevo, entrada, salida)
        destino.fc.weight.copy_(baseline.fc.weight.detach()[:, idx3])
        destino.fc.bias.copy_(baseline.fc.bias.detach())
        if not all(torch.isfinite(p).all() for p in destino.parameters()):
            raise RuntimeError("quedó algún peso sin copiar")
        logits = destino(torch.zeros(1, 3, 32, 32))
    if tuple(logits.shape) != (1, 100) or not torch.isfinite(logits).all():
        raise RuntimeError("la red podada no devuelve 100 logits finitos")
    return destino, {
        "anchos": anchos,
        "anchos_base": ANCHO_BASE,
        "bloques_por_etapa": BLOQUES_POR_ETAPA,
        "canales_etapa1": int(idx1.numel()),
        "canales_etapa2": int(idx2.numel()),
        "canales_etapa3": int(idx3.numel()),
    }
