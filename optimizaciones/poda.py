"""Poda estructurada de los canales intermedios de cada bloque residual.

En un bloque Basic la suma del atajo exige que la salida siga teniendo
los mismos canales. Se pueden sacar filtros de la primera convolución
(y las entradas correspondientes de la segunda) sin romper el atajo.
Eso baja pesos y MACs. El pico de activaciones, que depende de la
salida del bloque, no cambia.

Después hace un fine-tuning corto. El test no se usa.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from cifar100_opt.modelo import cargar_baseline
from cifar100_opt.rutas import asegurar_tp_en_path
from optimizaciones.comun import cerrar, entrenar, medir

NOMBRE = "poda"
FRACCION = 0.5
LR = 1e-2


def _conv(referencia: nn.Conv2d, cin: int, cout: int) -> nn.Conv2d:
    return nn.Conv2d(
        cin, cout, referencia.kernel_size, stride=referencia.stride,
        padding=referencia.padding, dilation=referencia.dilation, bias=False,
    )


def _bn(bn: nn.BatchNorm2d, indices: torch.Tensor) -> nn.BatchNorm2d:
    nuevo = nn.BatchNorm2d(len(indices), eps=bn.eps, momentum=bn.momentum)
    with torch.no_grad():
        nuevo.weight.copy_(bn.weight.data[indices])
        nuevo.bias.copy_(bn.bias.data[indices])
        nuevo.running_mean.copy_(bn.running_mean.data[indices])
        nuevo.running_var.copy_(bn.running_var.data[indices])
    return nuevo


def podar_bloque(bloque: nn.Module, fraccion: float) -> int:
    conv1 = bloque.c1[0]
    if not isinstance(conv1, nn.Conv2d):
        raise TypeError("se esperaba Conv+BatchNorm en la primera rama del bloque")
    canales = conv1.out_channels
    quedar = max(1, int(round(canales * (1.0 - fraccion))))
    if quedar >= canales:
        return 0
    importancia = conv1.weight.data.abs().sum(dim=(1, 2, 3))
    indices = torch.topk(importancia, quedar).indices.sort().values

    conv1_nuevo = _conv(conv1, conv1.in_channels, quedar)
    conv2 = bloque.c2[0]
    conv2_nuevo = _conv(conv2, quedar, conv2.out_channels)
    with torch.no_grad():
        conv1_nuevo.weight.copy_(conv1.weight.data[indices])
        conv2_nuevo.weight.copy_(conv2.weight.data[:, indices])
    bloque.c1 = nn.Sequential(conv1_nuevo, _bn(bloque.c1[1], indices), nn.ReLU(inplace=True))
    bloque.c2[0] = conv2_nuevo
    return canales - quedar


def aplicar(modelo: nn.Module, fraccion: float) -> int:
    asegurar_tp_en_path()
    from modelos import Basic

    quitados = 0
    for modulo in modelo.modules():
        if isinstance(modulo, Basic):
            quitados += podar_bloque(modulo, fraccion)
    return quitados


def ejecutar(opciones: dict | None = None) -> dict:
    opciones = opciones or {}
    epocas = int(opciones.get("epocas", 2))
    device = opciones.get("device", "cpu")
    print(
        f"\n=== {NOMBRE}: sacar el {FRACCION:.0%} de los canales intermedios "
        f"y fine-tuning de {epocas} épocas ===",
        flush=True,
    )
    modelo, _ = cargar_baseline()
    quitados = aplicar(modelo, FRACCION)
    print(f"  canales intermedios eliminados: {quitados}", flush=True)
    entrenamiento = entrenar(
        modelo, epocas=epocas, lr=LR, device=device,
        batch=int(opciones.get("batch", 64)), semilla=int(opciones.get("semilla", 0)),
    )
    medido = medir(modelo, NOMBRE, device=device)
    return cerrar({
        "nombre": NOMBRE,
        "tecnica": "poda estructurada de canales intermedios del bloque residual",
        "fraccion": FRACCION,
        "canales_quitados": quitados,
        "entrenamiento": entrenamiento,
        **medido,
    })


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from optimizaciones.comun import lanzar
    from optimizaciones.poda import ejecutar as _ejecutar
    lanzar(_ejecutar)
