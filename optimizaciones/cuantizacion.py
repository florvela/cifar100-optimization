"""Plega BatchNorm en la convolución y cuantiza los pesos a int8.

No reentrena. Es una prueba local de PTQ: los pesos se redondean a int8
y se vuelven a float para poder correr el modelo en PyTorch. No es la
cuantización de esp-ppq, que es la que cuenta para la materia.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from cifar100_opt.modelo import cargar_baseline
from optimizaciones.comun import cerrar, exactitud, medir, preparar_datos

NOMBRE = "cuantizacion"
BITS = 8


def fusionar_conv_bn(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    escala = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    nuevo = nn.Conv2d(
        conv.in_channels, conv.out_channels, conv.kernel_size,
        stride=conv.stride, padding=conv.padding, dilation=conv.dilation,
        groups=conv.groups, bias=True,
    )
    with torch.no_grad():
        nuevo.weight.copy_(conv.weight * escala.view(-1, 1, 1, 1))
        nuevo.bias.copy_(bn.bias - bn.running_mean * escala)
    return nuevo


def plegar(modelo: nn.Module) -> None:
    """Reemplaza cada Conv+BatchNorm por una Conv con bias. El modelo tiene que estar en eval."""
    for nombre, hijo in list(modelo.named_children()):
        if (
            isinstance(hijo, nn.Sequential)
            and len(hijo) >= 2
            and isinstance(hijo[0], nn.Conv2d)
            and isinstance(hijo[1], nn.BatchNorm2d)
        ):
            conv = fusionar_conv_bn(hijo[0], hijo[1])
            resto = list(hijo.children())[2:]
            nuevo = nn.Sequential(conv, *resto) if resto else conv
            setattr(modelo, nombre, nuevo)
            plegar(nuevo)
        else:
            plegar(hijo)


@torch.no_grad()
def cuantizar_pesos(modelo: nn.Module, bits: int = BITS) -> int:
    """Cuantización simétrica por canal de salida. El valor queda de nuevo en float."""
    qmax = 2 ** (bits - 1) - 1
    pesos = 0
    for modulo in modelo.modules():
        if not isinstance(modulo, (nn.Conv2d, nn.Linear)):
            continue
        peso = modulo.weight.data
        ejes = tuple(range(1, peso.ndim))
        maximo = peso.abs().amax(dim=ejes, keepdim=True).clamp(min=1e-8)
        escala = maximo / qmax
        cuantizado = (peso / escala).round().clamp(-qmax, qmax)
        peso.copy_(cuantizado * escala)
        pesos += peso.numel()
    return pesos


@torch.inference_mode()
def diferencia_maxima(modelo_a: nn.Module, modelo_b: nn.Module, n: int = 32) -> float:
    datos = preparar_datos()
    lote = datos["xva"][:n]
    return (modelo_a(lote) - modelo_b(lote)).abs().max().item()


def ejecutar(opciones: dict | None = None) -> dict:
    opciones = opciones or {}
    device = opciones.get("device", "cpu")
    print(f"\n=== {NOMBRE}: plegar BatchNorm y cuantizar pesos a {BITS} bits, sin reentrenar ===", flush=True)

    referencia, _ = cargar_baseline()
    modelo, _ = cargar_baseline()
    referencia.eval()
    modelo.eval()
    plegar(modelo)
    diferencia = diferencia_maxima(referencia, modelo)
    print(f"  diferencia máxima tras plegar BatchNorm: {diferencia:.3e}", flush=True)
    acc_plegado = exactitud(modelo, * _val(device), device, batch=int(opciones.get("batch", 128)))
    pesos = cuantizar_pesos(modelo, BITS)

    medido = medir(modelo, NOMBRE, device=device)
    del referencia
    return cerrar({
        "nombre": NOMBRE,
        "tecnica": "ptq de pesos int8 después de plegar BatchNorm",
        "bits": BITS,
        "pesos_cuantizados": pesos,
        "diferencia_plegado": diferencia,
        "accuracy_val_plegado": acc_plegado,
        **medido,
    })


def _val(device: str):
    del device
    datos = preparar_datos()
    return datos["xva"], datos["yva"]


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from optimizaciones.comun import lanzar
    from optimizaciones.cuantizacion import ejecutar as _ejecutar
    lanzar(_ejecutar)
