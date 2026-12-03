"""Factoriza las convoluciones 3×3 ya entrenadas con Tucker-2.

Una conv C_in→C_out, k×k pasa a ser
1×1 (C_in→R_in) → k×k (R_in→R_out) → 1×1 (R_out→C_out).
El BatchNorm que seguía a la conv queda en su lugar, así la salida
del bloque residual no cambia de forma. Las 1×1 no se tocan: con
este ratio no ahorran.

Después hace un fine-tuning corto. El test no se usa.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from cifar100_opt.modelo import cargar_baseline
from optimizaciones.comun import cerrar, entrenar, medir

NOMBRE = "factorizacion"
RATIO = 0.5
LR = 1e-2


def _costo(cin: int, cout: int, kh: int, kw: int) -> int:
    return cout * cin * kh * kw


def tucker2(conv: nn.Conv2d, ratio: float) -> nn.Module | None:
    """Devuelve las tres convs, o None si el ratio no reduce el costo."""
    peso = conv.weight.data
    cout, cin, kh, kw = peso.shape
    if conv.groups != 1 or (kh, kw) == (1, 1):
        return None
    rango_out = max(1, min(int(round(cout * ratio)), cout))
    rango_in = max(1, min(int(round(cin * ratio)), cin))
    costo_nuevo = cin * rango_in + rango_in * rango_out * kh * kw + rango_out * cout
    if costo_nuevo >= _costo(cin, cout, kh, kw):
        return None

    u_out = torch.linalg.svd(peso.reshape(cout, -1), full_matrices=False)[0][:, :rango_out]
    u_in = torch.linalg.svd(peso.permute(1, 0, 2, 3).reshape(cin, -1), full_matrices=False)[0][:, :rango_in]
    nucleo = torch.einsum("oihw,or,is->rshw", peso, u_out, u_in)

    entrada = nn.Conv2d(cin, rango_in, 1, bias=False)
    medio = nn.Conv2d(rango_in, rango_out, (kh, kw), stride=conv.stride, padding=conv.padding, bias=False)
    salida = nn.Conv2d(rango_out, cout, 1, bias=False)
    with torch.no_grad():
        entrada.weight.copy_(u_in.T.reshape(rango_in, cin, 1, 1))
        medio.weight.copy_(nucleo)
        salida.weight.copy_(u_out.reshape(cout, rango_out, 1, 1))
    return nn.Sequential(entrada, medio, salida)


def aplicar(modelo: nn.Module, ratio: float) -> int:
    objetivos = []
    for modulo in modelo.modules():
        for hijo in modulo.children():
            if isinstance(hijo, nn.Sequential) and isinstance(hijo[0], nn.Conv2d):
                objetivos.append(hijo)
    cambiadas = 0
    for seq in objetivos:
        reemplazo = tucker2(seq[0], ratio)
        if reemplazo is not None:
            seq[0] = reemplazo
            cambiadas += 1
    return cambiadas


def ejecutar(opciones: dict | None = None) -> dict:
    opciones = opciones or {}
    epocas = int(opciones.get("epocas", 2))
    device = opciones.get("device", "cpu")
    print(
        f"\n=== {NOMBRE}: Tucker-2 conservando el {RATIO:.0%} de los canales, "
        f"fine-tuning de {epocas} épocas ===",
        flush=True,
    )
    modelo, _ = cargar_baseline()
    cambiadas = aplicar(modelo, RATIO)
    print(f"  convoluciones 3×3 factorizadas: {cambiadas}", flush=True)
    entrenamiento = entrenar(
        modelo, epocas=epocas, lr=LR, device=device,
        batch=int(opciones.get("batch", 64)), semilla=int(opciones.get("semilla", 0)),
    )
    medido = medir(modelo, NOMBRE, device=device)
    return cerrar({
        "nombre": NOMBRE,
        "tecnica": "Tucker-2 de las conv 3x3, con el BatchNorm original detrás",
        "ratio": RATIO,
        "convs_factorizadas": cambiadas,
        "entrenamiento": entrenamiento,
        **medido,
    })


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from optimizaciones.comun import lanzar
    from optimizaciones.factorizacion import ejecutar as _ejecutar
    lanzar(_ejecutar)
