"""Entrenamiento de la segunda tanda.

Las pruebas de `optimizaciones/poda.py`, `factorizacion.py`, `arquitectura.py`
y `destilacion.py` quedan como estaban. Esta tanda escribe solo en la carpeta
que armó `scripts/run_tanda2.py` (`resultados/tanda2`).
"""

from __future__ import annotations

import tempfile
from pathlib import Path

from cifar100_opt.modelo import cargar_baseline
from cifar100_opt.rutas import asegurar_tp_en_path

LR = 0.1
ALPHA = 0.9
TEMPERATURA = 4.0


def chequear_presupuesto(modelo, macs_max: int, pico_max: int) -> dict:
    """Mide MACs y pico antes de entrenar. Si no entran en el nivel, corta."""
    asegurar_tp_en_path()
    from modelos import exportar_onnx

    from cifar100_opt.estaticas import metricas_oficiales

    fd, nombre = tempfile.mkstemp(suffix=".onnx")
    ruta = Path(nombre)
    try:
        import os
        os.close(fd)
        exportar_onnx(modelo, ruta)
        met = metricas_oficiales(ruta)
    finally:
        ruta.unlink(missing_ok=True)
    if not met.get("disponible"):
        raise RuntimeError(f"no pude medir el grafo: {met.get('motivo')}")
    if met["ops_no_permitidos"]:
        raise RuntimeError(f"ops fuera de ESP-DL: {met['ops_no_permitidos']}")
    macs = met["macs"]
    pico = met["pico_activaciones_bytes"]
    print(
        f"  presupuesto: {macs / 1e6:.2f} M MACs (tope {macs_max / 1e6:.0f} M)   "
        f"{pico / 1024:.1f} KB de pico (tope {pico_max / 1024:.0f} KB)   "
        f"{met['parametros']:,} parámetros",
        flush=True,
    )
    if macs > macs_max or pico > pico_max:
        raise RuntimeError("esta red no entra en el presupuesto del nivel")
    return met


def ejecutar_alumno(nombre: str, cfg: dict, tecnica: str, nivel: str, macs_max: int, pico_max: int, opciones: dict) -> dict:
    """Destila el baseline hacia una red nueva y la mide."""
    from optimizaciones.comun import cerrar, entrenar, medir

    asegurar_tp_en_path()
    from modelos import construir

    opciones = opciones or {}
    epocas = int(opciones.get("epocas", 80))
    device = opciones.get("device", "cpu")
    print(
        f"\n=== {nombre}: {tecnica}. {epocas} épocas, teacher ResNet-56, "
        f"alpha {ALPHA}, T {TEMPERATURA} ===",
        flush=True,
    )
    alumno = construir(cfg)
    chequear_presupuesto(alumno, macs_max, pico_max)
    teacher, _ = cargar_baseline()
    entrenamiento = entrenar(
        alumno, epocas=epocas, lr=LR, device=device,
        batch=int(opciones.get("batch", 64)), semilla=int(opciones.get("semilla", 0)),
        teacher=teacher, alpha=ALPHA, temperatura=TEMPERATURA,
    )
    medido = medir(alumno, nombre, device=device)
    return cerrar({
        "nombre": nombre,
        "tecnica": tecnica,
        "nivel_objetivo": nivel,
        "cfg": cfg,
        "alpha": ALPHA,
        "temperatura": TEMPERATURA,
        "entrenamiento": entrenamiento,
        **medido,
    })
