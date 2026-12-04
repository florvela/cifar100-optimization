"""Primera tanda: técnicas que cambian el grafo del baseline."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from busqueda.entrenar import entrenar
from busqueda.factorizacion import aplicar_svd_fc, aplicar_tucker, reemplazar_bloques
from busqueda.guardar import guardar_experimento, medir_experimento, tiene_pesos, ya_medido
from busqueda.optimizacion import plegar_bn
from busqueda.poda import poda_activaciones, poda_magnitud
from cifar100_opt.modelo import cargar_baseline


def _finetune(modelo, device, batch, teacher=None, alpha=0.5):
    return entrenar(
        modelo, device=device, batch=batch, lr=1e-2,
        teacher=teacher, alpha=alpha if teacher is not None else 0.0,
    )


def _desde_scratch(modelo, device, batch, teacher):
    return entrenar(
        modelo, device=device, batch=batch, lr=0.1,
        teacher=teacher, alpha=0.9,
        paciencia=12, max_epocas=200,
    )


def correr(
    carpeta: Path,
    device: str,
    batch: int,
    device_eval: str = "cpu",
    al_pesos: Callable[[dict], None] | None = None,
    al_medido: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Por experimento: entrenar → pesos+push → medir → push."""
    resultados = []
    baseline, _ = cargar_baseline()
    for p in baseline.parameters():
        p.requires_grad_(True)

    def _uno(nombre: str, tecnica: str, armar, entrenar_fn) -> None:
        if ya_medido(carpeta, "tanda1", nombre):
            print(f"  ya medido {nombre}, lo salto", flush=True)
            return
        print(f"\n=== tanda1: {nombre} ===", flush=True)
        if tiene_pesos(carpeta, "tanda1", nombre):
            print(f"  pesos de {nombre} ya estaban; mido", flush=True)
            reg = medir_experimento(carpeta, "tanda1", nombre, device_eval=device_eval)
            if al_medido is not None:
                al_medido(reg)
            resultados.append(reg)
            return
        m, info = armar()
        for p in m.parameters():
            p.requires_grad_(True)
        ent = entrenar_fn(m)
        reg = guardar_experimento(
            carpeta, "tanda1", nombre, m, tecnica,
            origen=None, entrenamiento=ent, device_eval=device_eval,
            extras={"detalle": info},
            al_pesos=al_pesos, al_medido=al_medido,
        )
        resultados.append(reg)

    _uno(
        "poda_magnitud",
        "poda estructurada por magnitud L1",
        lambda: poda_magnitud(baseline),
        lambda m: _finetune(m, device, batch, teacher=cargar_baseline()[0]),
    )
    _uno(
        "poda_activaciones",
        "poda estructurada por activaciones",
        lambda: poda_activaciones(baseline, device=device),
        lambda m: _finetune(m, device, batch, teacher=cargar_baseline()[0]),
    )
    _uno(
        "tucker",
        "Tucker-2 por energía singular",
        lambda: aplicar_tucker(baseline),
        lambda m: _finetune(m, device, batch, teacher=cargar_baseline()[0]),
    )
    _uno(
        "svd_fc",
        "SVD de la capa lineal",
        lambda: aplicar_svd_fc(baseline),
        lambda m: _finetune(m, device, batch, teacher=cargar_baseline()[0]),
    )
    _uno(
        "bn_folding",
        "BatchNorm folding",
        lambda: plegar_bn(baseline),
        lambda m: {"epocas": 0, "mejor_val": None, "historia": []},
    )
    _uno(
        "nas_dws",
        "NAS: bloques depthwise separable",
        lambda: reemplazar_bloques(baseline, "dws"),
        lambda m: _desde_scratch(m, device, batch, cargar_baseline()[0]),
    )
    _uno(
        "nas_ir",
        "NAS: bloques inverted residual",
        lambda: reemplazar_bloques(baseline, "ir"),
        lambda m: _desde_scratch(m, device, batch, cargar_baseline()[0]),
    )
    return resultados
