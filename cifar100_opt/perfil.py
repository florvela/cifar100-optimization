"""Una pasada de batch 1: formas, MACs y dónde está el costo.

Los MACs siguen la definición de evaluar.py: Conv y Linear, una imagen.
BatchNorm no suma MACs. El pico oficial de activaciones (tensores vivos
a la vez) lo calcula estaticas.py sobre el ONNX; acá solo se mide el
tensor de salida más grande.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn

_ORDEN_RESOLUCION = ("32x32", "16x16", "8x8", "fc")


def _macs_conv(modulo: nn.Conv2d, salida: torch.Tensor) -> int:
    _, canales, alto, ancho = salida.shape
    kh, kw = modulo.kernel_size
    cin_por_grupo = modulo.in_channels // modulo.groups
    return int(canales * alto * ancho * cin_por_grupo * kh * kw)


def _macs_linear(modulo: nn.Linear, salida: torch.Tensor) -> int:
    del salida
    return int(modulo.in_features * modulo.out_features)


def perfilar(modelo: nn.Module) -> dict:
    capas: list[dict] = []
    ganchos = []

    def gancho(nombre: str):
        def _gancho(modulo, _entrada, salida):
            if not torch.is_tensor(salida):
                return
            info = {
                "nombre": nombre,
                "tipo": modulo.__class__.__name__,
                "params": sum(p.numel() for p in modulo.parameters(recurse=False)),
                "salida": [int(d) for d in salida.shape],
                "macs": 0,
            }
            if isinstance(modulo, nn.Conv2d):
                info["macs"] = _macs_conv(modulo, salida)
                info.update({
                    "cin": modulo.in_channels,
                    "cout": modulo.out_channels,
                    "kernel": list(modulo.kernel_size),
                    "stride": list(modulo.stride),
                    "groups": modulo.groups,
                })
            elif isinstance(modulo, nn.Linear):
                info["macs"] = _macs_linear(modulo, salida)
                info.update({"cin": modulo.in_features, "cout": modulo.out_features})
            capas.append(info)

        return _gancho

    for nombre, modulo in modelo.named_modules():
        if isinstance(modulo, (nn.Conv2d, nn.Linear, nn.BatchNorm2d)):
            ganchos.append(modulo.register_forward_hook(gancho(nombre)))

    modelo.eval()
    entrada = torch.zeros(1, 3, 32, 32)
    with torch.inference_mode():
        logits = modelo(entrada)
    for gancho_registrado in ganchos:
        gancho_registrado.remove()

    if tuple(logits.shape) != (1, 100):
        raise RuntimeError(f"La salida debería ser [1, 100] y es {tuple(logits.shape)}")
    if not torch.isfinite(logits).all():
        raise RuntimeError("La salida tiene NaN o Inf")

    parametros = sum(p.numel() for p in modelo.parameters())
    buffers = sum(b.numel() for b in modelo.buffers())
    params_en_capas = sum(c["params"] for c in capas)
    if params_en_capas != parametros:
        raise RuntimeError(
            f"Los parámetros por capa ({params_en_capas:,}) no cierran con el modelo ({parametros:,})"
        )
    macs = sum(c["macs"] for c in capas)

    grupos: dict[str, dict] = {}
    for capa in capas:
        if capa["tipo"] == "Conv2d":
            alto, ancho = capa["salida"][-2], capa["salida"][-1]
            clave = f"{alto}x{ancho}"
        elif capa["tipo"] == "Linear":
            clave = "fc"
        else:
            continue
        grupo = grupos.setdefault(clave, {"resolucion": clave, "macs": 0, "params": 0, "capas": 0})
        grupo["macs"] += capa["macs"]
        grupo["params"] += capa["params"]
        grupo["capas"] += 1

    por_resolucion = [grupos[clave] for clave in _ORDEN_RESOLUCION if clave in grupos]
    por_resolucion.extend(grupo for clave, grupo in grupos.items() if clave not in _ORDEN_RESOLUCION)

    convoluciones = [c for c in capas if c["tipo"] == "Conv2d"]
    mayor = max(convoluciones, key=lambda c: math.prod(c["salida"]))
    elementos = math.prod(mayor["salida"])
    top_macs = sorted((c for c in capas if c["macs"] > 0), key=lambda c: c["macs"], reverse=True)[:8]

    return {
        "parametros": int(parametros),
        "buffers": int(buffers),
        "macs": int(macs),
        "logits_shape": [int(d) for d in logits.shape],
        "por_resolucion": por_resolucion,
        "top_macs": top_macs,
        "activacion_mas_grande": {
            "nombre": mayor["nombre"],
            "salida": mayor["salida"],
            "bytes_float32": int(elementos * 4),
            "bytes_int8": int(elementos),
        },
        "capas": capas,
    }
