"""Rutas del proyecto y del material de la materia.

El código y los resultados viven en este directorio. El modelo y el
módulo de datos se leen del TP, sin copiarlos.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROYECTO = Path(__file__).resolve().parents[1]
MATERIA = PROYECTO.parent
TP = MATERIA / "evaluaciones" / "tp_cifar100"

PTH = TP / "baseline_resnet56.pth"
ONNX = TP / "baseline_resnet56.onnx"
REGLAS = TP / "reglas.json"

CACHE = PROYECTO / ".cache" / "cifar100"
RESULTADOS = PROYECTO / "resultados"


def asegurar_tp_en_path() -> None:
    """Permite importar `modelos`, `datos` y `evaluar` del enunciado."""
    ruta = str(TP)
    if ruta not in sys.path:
        sys.path.insert(0, ruta)


def exigir(ruta: Path, que: str) -> Path:
    if not ruta.is_file():
        raise FileNotFoundError(f"No encuentro {que}: {ruta}")
    return ruta
