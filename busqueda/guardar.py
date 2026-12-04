"""Guarda cada experimento. No pisa modelos anteriores."""

from __future__ import annotations

import json
import shutil
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn

from busqueda.medir import exportar, evaluar_oficial, niveles_de
from cifar100_opt.rutas import RESULTADOS


def iniciar_corrida(nombre: str | None = None) -> Path:
    momento = datetime.now().strftime("%Y%m%d-%H%M%S")
    carpeta = RESULTADOS / "busqueda" / (nombre or momento)
    repetida = 2
    while carpeta.exists():
        carpeta = RESULTADOS / "busqueda" / f"{(nombre or momento)}-{repetida}"
        repetida += 1
    (carpeta / "tanda1").mkdir(parents=True)
    (carpeta / "tanda2").mkdir(parents=True)
    for nivel in ("bronce", "plata", "oro"):
        (carpeta / nivel).mkdir()
    return carpeta


def ultima_corrida() -> Path | None:
    base = RESULTADOS / "busqueda"
    if not base.is_dir():
        return None
    candidatas = sorted(p for p in base.iterdir() if p.is_dir() and (p / "tanda1").is_dir())
    return candidatas[-1] if candidatas else None


def _jsonable(obj):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, (float, int, str, bool)) or obj is None:
        return obj
    return str(obj)


def guardar_experimento(
    carpeta: Path,
    tanda: str,
    nombre: str,
    modelo: nn.Module,
    tecnica: str,
    origen: str | None,
    entrenamiento: dict | None,
    device_eval: str = "cpu",
    extras: dict | None = None,
    saltar_evaluar: bool = False,
    heredado: dict | None = None,
) -> dict:
    """Guarda pesos, onnx y la medición. Si cumple una fila, copia a esa carpeta."""
    destino = carpeta / tanda
    if origen:
        destino = destino / origen
    destino.mkdir(parents=True, exist_ok=True)
    ruta_pth = destino / f"{nombre}.pth"
    ruta_onnx = destino / f"{nombre}.onnx"
    ruta_json = destino / f"{nombre}.json"
    ruta_espdl = destino / f"{nombre}.espdl"
    ruta_eval = destino / f"{nombre}.evaluar.json"

    if ruta_json.is_file() and ruta_pth.is_file() and ruta_onnx.is_file():
        print(f"  ya existe {ruta_json}, lo salto", flush=True)
        return json.loads(ruta_json.read_text())

    torch.save({"state_dict": modelo.state_dict(), "tecnica": tecnica, "origen": origen}, ruta_pth)
    exportar(modelo, ruta_onnx)

    if saltar_evaluar and heredado is not None:
        evaluacion = dict(heredado)
        evaluacion["nota"] = (
            "Misma medición que el modelo de origen: esta técnica no cambia el grafo "
            "que ve evaluar.py."
        )
        ruta_eval.write_text(json.dumps(_jsonable(evaluacion), indent=2, ensure_ascii=False) + "\n")
        if Path(heredado.get("espdl_copiado", "")).is_file():
            shutil.copy2(heredado["espdl_copiado"], ruta_espdl)
    else:
        print(f"  evaluar.py sobre {ruta_onnx.name} ...", flush=True)
        evaluacion = evaluar_oficial(ruta_onnx, ruta_espdl, ruta_eval, device=device_eval)

    niveles = niveles_de(evaluacion)
    registro = {
        "nombre": nombre,
        "tanda": tanda,
        "tecnica": tecnica,
        "origen": origen,
        "entrenamiento": entrenamiento,
        "evaluacion": {
            "macs": evaluacion.get("macs"),
            "pico_activaciones_bytes": evaluacion.get("pico_activaciones_bytes"),
            "pesos_bytes": evaluacion.get("pesos_bytes"),
            "parametros": evaluacion.get("parametros"),
            "acc_int8": evaluacion.get("acc_int8"),
            "acc_float": evaluacion.get("acc_float"),
            "niveles": niveles,
            "compite": evaluacion.get("compite"),
            "score": evaluacion.get("score"),
        },
        "niveles": niveles,
        "pth": str(ruta_pth),
        "onnx": str(ruta_onnx),
        "espdl": str(ruta_espdl) if ruta_espdl.is_file() else None,
        "evaluar_json": str(ruta_eval),
        **(extras or {}),
    }
    ruta_json.write_text(json.dumps(_jsonable(registro), indent=2, ensure_ascii=False) + "\n")

    for nivel in niveles:
        carpeta_nivel = carpeta / nivel.lower()
        carpeta_nivel.mkdir(exist_ok=True)
        for src in (ruta_pth, ruta_onnx, ruta_json):
            shutil.copy2(src, carpeta_nivel / src.name)
        if ruta_espdl.is_file():
            shutil.copy2(ruta_espdl, carpeta_nivel / ruta_espdl.name)

    _anotar_indice(carpeta, registro)
    _actualizar_tabla(carpeta)
    print(
        f"  guardado {nombre}: int8={registro['evaluacion'].get('acc_int8')}  "
        f"espdl={registro['evaluacion'].get('pesos_bytes')}  niveles={niveles or 'ninguno'}",
        flush=True,
    )
    return registro


def _anotar_indice(carpeta: Path, registro: dict) -> None:
    ruta = carpeta / "indice.jsonl"
    with ruta.open("a", encoding="utf-8") as archivo:
        archivo.write(json.dumps(_jsonable({
            "nombre": registro["nombre"],
            "tanda": registro["tanda"],
            "tecnica": registro["tecnica"],
            "origen": registro["origen"],
            "niveles": registro["niveles"],
            "acc_int8": registro["evaluacion"].get("acc_int8"),
            "pesos_bytes": registro["evaluacion"].get("pesos_bytes"),
            "macs": registro["evaluacion"].get("macs"),
            "pico_activaciones_bytes": registro["evaluacion"].get("pico_activaciones_bytes"),
        }), ensure_ascii=False) + "\n")


def _actualizar_tabla(carpeta: Path) -> None:
    from busqueda.tabla import armar_tabla

    armar_tabla(carpeta)


def listar_tanda1(carpeta: Path) -> list[dict]:
    base = carpeta / "tanda1"
    if not base.is_dir():
        return []
    filas = []
    for ruta in sorted(base.glob("*.json")):
        if ruta.name.endswith(".evaluar.json"):
            continue
        filas.append(json.loads(ruta.read_text()))
    return filas
