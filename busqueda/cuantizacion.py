"""QAT con straight-through estimator, antes del PTQ de evaluar.py."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


class _FakeQuantSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bits):
        qmax = 2 ** (bits - 1) - 1
        if x.ndim >= 2:
            ejes = tuple(range(1, x.ndim))
            maximo = x.abs().amax(dim=ejes, keepdim=True).clamp(min=1e-8)
        else:
            maximo = x.abs().amax().clamp(min=1e-8)
        escala = maximo / qmax
        return (x / escala).round().clamp(-qmax, qmax) * escala

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class ConvQAT(nn.Module):
    def __init__(self, conv: nn.Conv2d, bits: int = 8):
        super().__init__()
        self.conv = conv
        self.bits = bits

    def forward(self, x):
        w = _FakeQuantSTE.apply(self.conv.weight, self.bits)
        return nn.functional.conv2d(
            x, w, self.conv.bias, self.conv.stride, self.conv.padding,
            self.conv.dilation, self.conv.groups,
        )


def envolver_qat(modelo: nn.Module, bits: int = 8) -> tuple[nn.Module, dict]:
    modelo = copy.deepcopy(modelo).cpu()
    envueltas = 0

    def recorrer(modulo: nn.Module) -> None:
        nonlocal envueltas
        for nombre, hijo in list(modulo.named_children()):
            if isinstance(hijo, nn.Conv2d):
                setattr(modulo, nombre, ConvQAT(hijo, bits))
                envueltas += 1
            else:
                recorrer(hijo)

    recorrer(modelo)
    return modelo, {"convs_qat": envueltas, "bits": bits}


def proyectar_int8(modelo: nn.Module, bits: int = 8) -> nn.Module:
    """Deja los pesos en la grilla int8 (sigue siendo float)."""
    qmax = 2 ** (bits - 1) - 1
    with torch.no_grad():
        for modulo in modelo.modules():
            conv = modulo.conv if isinstance(modulo, ConvQAT) else modulo
            if not isinstance(conv, (nn.Conv2d, nn.Linear)):
                continue
            peso = conv.weight.data
            ejes = tuple(range(1, peso.ndim))
            maximo = peso.abs().amax(dim=ejes, keepdim=True).clamp(min=1e-8)
            escala = maximo / qmax
            peso.copy_((peso / escala).round().clamp(-qmax, qmax) * escala)
    return modelo


def desempaquetar_qat(modelo: nn.Module) -> nn.Module:
    """Saca los wrappers QAT y deja convs normales con los pesos actuales."""
    def recorrer(modulo: nn.Module) -> None:
        for nombre, hijo in list(modulo.named_children()):
            if isinstance(hijo, ConvQAT):
                setattr(modulo, nombre, hijo.conv)
            else:
                recorrer(hijo)
    recorrer(modelo)
    return modelo
