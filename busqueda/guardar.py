"""Guarda cada experimento. No pisa modelos anteriores.

Orden fijo: pesos a disco → (push) → medir → json → (push).
Así el cómputo de entrenamiento no se pierde si evaluar.py se cae.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Callable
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


def destino_experimento(carpeta: Path, tanda: str, nombre: str, origen: str | None = None) -> Path:
    destino = carpeta / tanda
    if origen:
        destino = destino / origen
    return destino


def rutas_experimento(carpeta: Path, tanda: str, nombre: str, origen: str | None = None) -> dict[str, Path]:
    destino = destino_experimento(carpeta, tanda, nombre, origen)
    return {
        "destino": destino,
        "pth": destino / f"{nombre}.pth",
        "onnx": destino / f"{nombre}.onnx",
        "meta": destino / f"{nombre}.meta.json",
        "json": destino / f"{nombre}.json",
        "espdl": destino / f"{nombre}.espdl",
        "eval": destino / f"{nombre}.evaluar.json",
    }


def ya_medido(carpeta: Path, tanda: str, nombre: str, origen: str | None = None) -> bool:
    r = rutas_experimento(carpeta, tanda, nombre, origen)
    return r["json"].is_file() and r["pth"].is_file() and r["onnx"].is_file()


def tiene_pesos(carpeta: Path, tanda: str, nombre: str, origen: str | None = None) -> bool:
    r = rutas_experimento(carpeta, tanda, nombre, origen)
    return r["pth"].is_file() and r["onnx"].is_file()


# Compat con llamadas viejas.
ya_guardado = ya_medido


def guardar_pesos(
    carpeta: Path,
    tanda: str,
    nombre: str,
    modelo: nn.Module,
    tecnica: str,
    origen: str | None,
    entrenamiento: dict | None,
    extras: dict | None = None,
) -> dict:
    """Persiste .pth + .onnx + meta. Todavía no corre evaluar.py."""
    r = rutas_experimento(carpeta, tanda, nombre, origen)
    r["destino"].mkdir(parents=True, exist_ok=True)

    if r["pth"].is_file() and r["onnx"].is_file() and r["meta"].is_file():
        print(f"  pesos ya estaban en {r['pth'].name}", flush=True)
        return json.loads(r["meta"].read_text())

    torch.save(
        {
            "state_dict": modelo.state_dict(),
            "tecnica": tecnica,
            "origen": origen,
            "entrenamiento": entrenamiento,
            **(extras or {}),
        },
        r["pth"],
    )
    exportar(modelo, r["onnx"])
    meta = {
        "nombre": nombre,
        "tanda": tanda,
        "tecnica": tecnica,
        "origen": origen,
        "entrenamiento": entrenamiento,
        "pth": str(r["pth"]),
        "onnx": str(r["onnx"]),
        "pendiente_evaluar": True,
        **(extras or {}),
    }
    r["meta"].write_text(json.dumps(_jsonable(meta), indent=2, ensure_ascii=False) + "\n")
    print(f"  pesos guardados: {r['pth'].name} + {r['onnx'].name}", flush=True)
    return meta


def medir_experimento(
    carpeta: Path,
    tanda: str,
    nombre: str,
    origen: str | None = None,
    device_eval: str = "cpu",
    saltar_evaluar: bool = False,
    heredado: dict | None = None,
) -> dict:
    """Corre evaluar.py (o hereda) y escribe el .json final."""
    r = rutas_experimento(carpeta, tanda, nombre, origen)
    if r["json"].is_file() and r["pth"].is_file() and r["onnx"].is_file():
        print(f"  ya existe {r['json'].name}, lo salto", flush=True)
        return json.loads(r["json"].read_text())

    if not r["pth"].is_file() or not r["onnx"].is_file():
        raise FileNotFoundError(f"faltan pesos para medir {tanda}/{nombre}")

    meta = {}
    if r["meta"].is_file():
        meta = json.loads(r["meta"].read_text())

    error_evaluar = None
    if saltar_evaluar and heredado is not None:
        evaluacion = dict(heredado)
        evaluacion["nota"] = (
            "Misma medición que el modelo de origen: esta técnica no cambia el grafo "
            "que ve evaluar.py."
        )
        r["eval"].write_text(json.dumps(_jsonable(evaluacion), indent=2, ensure_ascii=False) + "\n")
        if Path(heredado.get("espdl_copiado", "")).is_file():
            shutil.copy2(heredado["espdl_copiado"], r["espdl"])
    else:
        print(f"  evaluar.py sobre {r['onnx'].name} ...", flush=True)
        try:
            evaluacion = evaluar_oficial(r["onnx"], r["espdl"], r["eval"], device=device_eval)
        except Exception as exc:  # noqa: BLE001
            error_evaluar = str(exc)
            print(f"  evaluar.py falló; registro igual: {exc}", flush=True)
            evaluacion = {
                "macs": None,
                "pico_activaciones_bytes": None,
                "pesos_bytes": None,
                "parametros": None,
                "acc_int8": None,
                "acc_float": None,
                "niveles": [],
                "compite": False,
                "score": None,
                "error": error_evaluar,
            }

    niveles = niveles_de(evaluacion)
    registro = {
        "nombre": nombre,
        "tanda": tanda,
        "tecnica": meta.get("tecnica"),
        "origen": origen,
        "entrenamiento": meta.get("entrenamiento"),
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
            **({"error": error_evaluar} if error_evaluar else {}),
        },
        "niveles": niveles,
        "pth": str(r["pth"]),
        "onnx": str(r["onnx"]),
        "espdl": str(r["espdl"]) if r["espdl"].is_file() else None,
        "evaluar_json": str(r["eval"]) if r["eval"].is_file() else None,
        **{k: v for k, v in meta.items() if k not in {
            "nombre", "tanda", "tecnica", "origen", "entrenamiento",
            "pth", "onnx", "pendiente_evaluar",
        }},
    }
    r["json"].write_text(json.dumps(_jsonable(registro), indent=2, ensure_ascii=False) + "\n")

    for nivel in niveles:
        carpeta_nivel = carpeta / nivel.lower()
        carpeta_nivel.mkdir(exist_ok=True)
        for src in (r["pth"], r["onnx"], r["json"]):
            shutil.copy2(src, carpeta_nivel / src.name)
        if r["espdl"].is_file():
            shutil.copy2(r["espdl"], carpeta_nivel / r["espdl"].name)

    _anotar_indice(carpeta, registro)
    _actualizar_tabla(carpeta)
    print(
        f"  medido {nombre}: int8={registro['evaluacion'].get('acc_int8')}  "
        f"espdl={registro['evaluacion'].get('pesos_bytes')}  niveles={niveles or 'ninguno'}",
        flush=True,
    )
    return registro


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
    al_pesos: Callable[[dict], None] | None = None,
    al_medido: Callable[[dict], None] | None = None,
) -> dict:
    """Pesos → callback → medir → callback. El cómputo queda a salvo antes de evaluar."""
    if ya_medido(carpeta, tanda, nombre, origen):
        print(f"  ya medido {nombre}, lo salto", flush=True)
        r = rutas_experimento(carpeta, tanda, nombre, origen)
        return json.loads(r["json"].read_text())

    meta = guardar_pesos(
        carpeta, tanda, nombre, modelo, tecnica, origen, entrenamiento, extras=extras,
    )
    if al_pesos is not None:
        al_pesos(meta)

    registro = medir_experimento(
        carpeta, tanda, nombre, origen,
        device_eval=device_eval, saltar_evaluar=saltar_evaluar, heredado=heredado,
    )
    if al_medido is not None:
        al_medido(registro)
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
        if ruta.name.endswith(".evaluar.json") or ruta.name.endswith(".meta.json"):
            continue
        filas.append(json.loads(ruta.read_text()))
    return filas
