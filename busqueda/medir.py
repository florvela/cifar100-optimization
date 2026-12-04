"""Mide un modelo con el evaluador oficial del curso."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from cifar100_opt.rutas import CURSO, REGLAS, asegurar_tp_en_path


def exportar(modelo, ruta: Path) -> None:
    asegurar_tp_en_path()
    from modelos import exportar_onnx

    exportar_onnx(modelo, ruta)


def metricas_rapidas(modelo) -> dict:
    """MACs, pico y parámetros sin cuantizar."""
    asegurar_tp_en_path()
    from cifar100_opt.estaticas import metricas_oficiales

    with tempfile.TemporaryDirectory() as tmp:
        ruta = Path(tmp) / "m.onnx"
        exportar(modelo, ruta)
        return metricas_oficiales(ruta)


def evaluar_oficial(onnx: Path, espdl: Path, json_out: Path, device: str = "cpu") -> dict:
    """Corre curso/evaluar.py. El resultado oficial es en CPU."""
    env = os.environ.copy()
    env["PYTHONPATH"] = str(CURSO) + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONHASHSEED"] = "0"
    cmd = [
        sys.executable, str(CURSO / "evaluar.py"), str(onnx),
        "--json", str(json_out), "--espdl", str(espdl), "--device", device,
    ]
    proc = subprocess.run(cmd, cwd=str(CURSO), capture_output=True, text=True, env=env)
    if proc.returncode != 0 and not json_out.is_file():
        raise RuntimeError(
            f"evaluar.py falló ({proc.returncode})\n"
            f"stdout:\n{proc.stdout[-2000:]}\nstderr:\n{proc.stderr[-2000:]}"
        )
    datos = json.loads(json_out.read_text())
    datos["log_evaluar"] = (proc.stdout or "")[-4000:]
    return datos


def niveles_de(resultado: dict) -> list[str]:
    if "niveles" in resultado and isinstance(resultado["niveles"], list):
        return list(resultado["niveles"])
    reglas = json.loads(REGLAS.read_text())["niveles"]
    if "acc_int8" not in resultado or "pesos_bytes" not in resultado:
        return []
    entra = []
    for nivel in reglas:
        if (
            resultado["pesos_bytes"] <= nivel["pesos_max"]
            and resultado["pico_activaciones_bytes"] <= nivel["activ_max"]
            and resultado["macs"] <= nivel["macs_max"]
            and resultado["acc_int8"] >= nivel["acc_min"]
        ):
            entra.append(nivel["nombre"])
    return entra
