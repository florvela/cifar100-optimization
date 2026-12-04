"""Primera tanda: técnicas que cambian el grafo del baseline."""

from __future__ import annotations

from pathlib import Path

import torch

from busqueda.entrenar import entrenar
from busqueda.factorizacion import aplicar_svd_fc, aplicar_tucker, reemplazar_bloques
from busqueda.guardar import guardar_experimento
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


def correr(carpeta: Path, device: str, batch: int, device_eval: str = "cpu") -> list[dict]:
    resultados = []
    baseline, _ = cargar_baseline()
    for p in baseline.parameters():
        p.requires_grad_(True)

    experimentos = []

    print("\n=== tanda1: poda_magnitud ===", flush=True)
    m, info = poda_magnitud(baseline)
    for p in m.parameters():
        p.requires_grad_(True)
    teacher, _ = cargar_baseline()
    ent = _finetune(m, device, batch, teacher=teacher)
    experimentos.append(("poda_magnitud", m, "poda estructurada por magnitud L1", info, ent))

    print("\n=== tanda1: poda_activaciones ===", flush=True)
    m, info = poda_activaciones(baseline, device=device)
    for p in m.parameters():
        p.requires_grad_(True)
    teacher, _ = cargar_baseline()
    ent = _finetune(m, device, batch, teacher=teacher)
    experimentos.append(("poda_activaciones", m, "poda estructurada por activaciones", info, ent))

    print("\n=== tanda1: tucker ===", flush=True)
    m, info = aplicar_tucker(baseline)
    for p in m.parameters():
        p.requires_grad_(True)
    teacher, _ = cargar_baseline()
    ent = _finetune(m, device, batch, teacher=teacher)
    experimentos.append(("tucker", m, "Tucker-2 por energía singular", info, ent))

    print("\n=== tanda1: svd_fc ===", flush=True)
    m, info = aplicar_svd_fc(baseline)
    for p in m.parameters():
        p.requires_grad_(True)
    teacher, _ = cargar_baseline()
    ent = _finetune(m, device, batch, teacher=teacher)
    experimentos.append(("svd_fc", m, "SVD de la capa lineal", info, ent))

    print("\n=== tanda1: bn_folding ===", flush=True)
    m, info = plegar_bn(baseline)
    # BN folding no necesita reentrenar; igual medimos
    experimentos.append(("bn_folding", m, "BatchNorm folding", info, {"epocas": 0, "mejor_val": None, "historia": []}))

    print("\n=== tanda1: nas_dws ===", flush=True)
    m, info = reemplazar_bloques(baseline, "dws")
    for p in m.parameters():
        p.requires_grad_(True)
    teacher, _ = cargar_baseline()
    ent = _desde_scratch(m, device, batch, teacher)
    experimentos.append(("nas_dws", m, "NAS: bloques depthwise separable", info, ent))

    print("\n=== tanda1: nas_ir ===", flush=True)
    m, info = reemplazar_bloques(baseline, "ir")
    for p in m.parameters():
        p.requires_grad_(True)
    teacher, _ = cargar_baseline()
    ent = _desde_scratch(m, device, batch, teacher)
    experimentos.append(("nas_ir", m, "NAS: bloques inverted residual", info, ent))

    for nombre, modelo, tecnica, info, ent in experimentos:
        reg = guardar_experimento(
            carpeta, "tanda1", nombre, modelo, tecnica,
            origen=None, entrenamiento=ent, device_eval=device_eval, extras={"detalle": info},
        )
        resultados.append(reg)
    return resultados
