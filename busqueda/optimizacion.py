"""Optimización algorítmica: BN folding y registros que no cambian el grafo."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


def _fold_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    gamma = bn.weight.data
    beta = bn.bias.data
    mean = bn.running_mean.data
    var = bn.running_var.data
    scale = gamma / torch.sqrt(var + bn.eps)
    W = conv.weight.data * scale.view(-1, 1, 1, 1)
    b_conv = conv.bias.data if conv.bias is not None else torch.zeros(conv.out_channels, device=W.device)
    b = (b_conv - mean) * scale + beta
    nuevo = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
        groups=conv.groups, bias=True,
    )
    with torch.no_grad():
        nuevo.weight.copy_(W)
        nuevo.bias.copy_(b)
    return nuevo


def plegar_bn(modelo: nn.Module) -> tuple[nn.Module, dict]:
    """Absorbe cada BatchNorm que sigue a una Conv dentro de esa Conv."""
    modelo = copy.deepcopy(modelo).cpu().eval()
    plegados = 0

    def recorrer(modulo: nn.Module) -> None:
        nonlocal plegados
        for nombre, hijo in list(modulo.named_children()):
            if isinstance(hijo, nn.Sequential):
                capas = list(hijo.children())
                nuevas = []
                i = 0
                while i < len(capas):
                    if (
                        i + 1 < len(capas)
                        and isinstance(capas[i], nn.Conv2d)
                        and isinstance(capas[i + 1], nn.BatchNorm2d)
                    ):
                        nuevas.append(_fold_conv_bn(capas[i], capas[i + 1]))
                        plegados += 1
                        i += 2
                        if i < len(capas) and isinstance(capas[i], nn.ReLU):
                            nuevas.append(capas[i])
                            i += 1
                    else:
                        nuevas.append(capas[i])
                        i += 1
                setattr(modulo, nombre, nn.Sequential(*nuevas))
                recorrer(getattr(modulo, nombre))
            else:
                recorrer(hijo)

    recorrer(modelo)
    modelo.eval()
    return modelo, {"bn_plegados": plegados}


ALGORITMOS_SIN_CAMBIO_DE_GRAFO = (
    "winograd",
    "fft",
    "im2col",
    "simd",
)
