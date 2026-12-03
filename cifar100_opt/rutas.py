"""Rutas del proyecto.

`curso/` es una copia de lo que usa este repo del enunciado (datos, modelo,
evaluador, baseline). El original de la materia no se toca. Quien clona
este repositorio puede correr todo sin el resto de la materia.
"""

from __future__ import annotations

import sys
from pathlib import Path

PROYECTO = Path(__file__).resolve().parents[1]
CURSO = PROYECTO / "curso"

PTH = CURSO / "baseline_resnet56.pth"
ONNX = CURSO / "baseline_resnet56.onnx"
REGLAS = CURSO / "reglas.json"

CACHE = PROYECTO / ".cache" / "cifar100"
RESULTADOS = PROYECTO / "resultados"


def asegurar_tp_en_path() -> None:
    """Permite importar `modelos`, `datos` y `evaluar` desde `curso/`."""
    ruta = str(CURSO)
    if ruta not in sys.path:
        sys.path.insert(0, ruta)


def exigir(ruta: Path, que: str) -> Path:
    if not ruta.is_file():
        raise FileNotFoundError(f"No encuentro {que}: {ruta}")
    return ruta
