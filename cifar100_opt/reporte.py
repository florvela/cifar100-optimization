"""Arma, imprime y guarda el informe de la corrida baseline."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from datetime import date
from pathlib import Path

import torch

from cifar100_opt.rutas import ONNX, PTH, REGLAS, RESULTADOS


def _cpu() -> str:
    try:
        return subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return platform.processor() or platform.machine()


def maquina() -> dict:
    return {
        "sistema": platform.platform(),
        "cpu": _cpu(),
        "cpu_count": os.cpu_count(),
        "torch": torch.__version__,
        "hilos_torch": torch.get_num_threads(),
        "mps": bool(torch.backends.mps.is_available()),
    }


def cargar_reglas() -> dict:
    return json.loads(REGLAS.read_text())


def jsonable(valor):
    if isinstance(valor, tuple):
        return [jsonable(parte) for parte in valor]
    if isinstance(valor, dict):
        return {clave: jsonable(contenido) for clave, contenido in valor.items()}
    if isinstance(valor, list):
        return [jsonable(parte) for parte in valor]
    return valor


def _kb(cantidad: int | float) -> str:
    return f"{cantidad / 1024:.1f} KB"


def _mb(cantidad: int | float) -> str:
    return f"{cantidad / 1024 / 1024:.2f} MB"


def _millones(cantidad: int | float) -> str:
    return f"{cantidad / 1e6:.2f} M"


def _pct(parte: float, total: float) -> str:
    if total == 0:
        return "0%"
    return f"{100 * parte / total:.1f}%"


def _fila(etiqueta: str, valor: str) -> str:
    return f"  {etiqueta:<32} {valor}"


def _grupos_de_capas(capas: list[dict]) -> list[dict]:
    grupos: dict[tuple, dict] = {}
    for capa in capas:
        if capa["macs"] <= 0:
            continue
        if capa["tipo"] == "Conv2d":
            alto, ancho = capa["salida"][-2], capa["salida"][-1]
            clave = (capa["cin"], capa["cout"], tuple(capa["kernel"]), tuple(capa["stride"]), alto, ancho)
            etiqueta = f"{capa['cin']}→{capa['cout']}  k{capa['kernel'][0]}  s{capa['stride'][0]}  {alto}x{ancho}"
        else:
            clave = ("fc", capa["cin"], capa["cout"])
            etiqueta = f"fc {capa['cin']}→{capa['cout']}"
        grupo = grupos.setdefault(clave, {"etiqueta": etiqueta, "n": 0, "macs_una": capa["macs"], "macs_total": 0})
        grupo["n"] += 1
        grupo["macs_total"] += capa["macs"]
    return sorted(grupos.values(), key=lambda grupo: grupo["macs_total"], reverse=True)


def _latencia(lineas: list[str], medicion: dict) -> None:
    lineas.append(_fila(
        medicion["device"],
        f"{medicion['ms_media_bucle']:.2f} ms/lote   "
        f"{medicion['ms_por_imagen']:.2f} ms/imagen   "
        f"{medicion['imagenes_por_segundo']:.1f} img/s",
    ))
    lineas.append(_fila(
        "",
        f"mediana {medicion['ms_mediana']:.2f}   "
        f"p95 {medicion['ms_p95']:.2f}   "
        f"min {medicion['ms_min']:.2f}   "
        f"max {medicion['ms_max']:.2f}",
    ))


def texto_reporte(reporte: dict) -> str:
    tamano = reporte["tamano"]
    perfil = reporte["perfil"]
    oficial = reporte["estaticas_oficiales"]
    referencia = reporte["referencia_enunciado"]
    lineas: list[str] = []
    agregar = lineas.append

    agregar("Baseline ResNet-56 — corrida local, sin optimizar")
    agregar(f"Fecha: {reporte['fecha']}")
    hilos = reporte["maquina"]["hilos_torch"]
    cpus = reporte["maquina"]["cpu_count"]
    agregar(f"Máquina: {reporte['maquina']['cpu']}  ({cpus} núcleos)")
    agregar(f"PyTorch {reporte['maquina']['torch']}  usó {hilos} de {cpus} hilos")
    agregar("")
    agregar("Archivos")
    agregar(_fila(".pth", _mb(tamano["pth_bytes"])))
    agregar(_fila(".onnx", _mb(tamano["onnx_bytes"])))
    agregar(_fila("pesos float32", _mb(tamano["parametros_bytes_float32"])))
    agregar(_fila("buffers BatchNorm", _mb(tamano["buffers_bytes_float32"])))
    agregar(_fila("parámetros PyTorch", f"{perfil['parametros']:,}"))
    if oficial.get("disponible"):
        agregar(_fila("parámetros ONNX", f"{oficial['parametros']:,}"))
        diferencia = perfil["parametros"] - oficial["parametros"]
        if diferencia:
            agregar(_fila(
                "diferencia",
                f"{diferencia:,}  (la escala del BatchNorm; en el ONNX ya está plegada en la conv)",
            ))
    agregar("")
    agregar("Cómputo por imagen")
    agregar(_fila("MACs (PyTorch)", _millones(perfil["macs"])))
    if oficial.get("disponible"):
        agregar(_fila("MACs (evaluar.py)", _millones(oficial["macs"])))
        agregar(_fila(
            "pico de activaciones",
            f"{_kb(oficial['pico_activaciones_bytes'])}  en {oficial['pico_en']}",
        ))
        if oficial["ops_no_permitidos"]:
            agregar(_fila("ops no permitidos", ", ".join(oficial["ops_no_permitidos"])))
        else:
            agregar(_fila("ops", "todos están en la lista de ESP-DL"))
    else:
        agregar(_fila("evaluar.py", f"no se pudo correr ({oficial.get('motivo', 'sin detalle')})"))

    activa = perfil["activacion_mas_grande"]
    agregar(_fila(
        "activación más grande",
        f"{_kb(activa['bytes_int8'])} int8   {_kb(activa['bytes_float32'])} float32   {activa['nombre']}",
    ))
    if oficial.get("disponible") and oficial["pico_activaciones_bytes"] == 3 * activa["bytes_int8"]:
        agregar(
            "  El pico no es ese tensor solo: en el primer bloque residual están vivos"
            f" la entrada y las dos convoluciones, 3 × {_kb(activa['bytes_int8'])}."
        )
    agregar("")
    agregar(f"  {'resolución':<12} {'MACs':>10} {'%':>8} {'capas':>8}")
    for grupo in perfil["por_resolucion"]:
        agregar(
            f"  {grupo['resolucion']:<12} {_millones(grupo['macs']):>10} "
            f"{_pct(grupo['macs'], perfil['macs']):>8} {grupo['capas']:>8}"
        )
    agregar("")
    agregar("Costo por tipo de capa")
    for grupo in _grupos_de_capas(perfil["capas"]):
        agregar(
            f"  {grupo['n']:>3} ×  {grupo['etiqueta']:<22} "
            f"{_millones(grupo['macs_una']):>8} c/u   {_millones(grupo['macs_total']):>8}   "
            f"{_pct(grupo['macs_total'], perfil['macs'])}"
        )

    agregar("")
    agregar(f"Latencia float32, batch {reporte['latencia_batch']}, sin cuantizar")
    for medicion in reporte["latencia"]:
        _latencia(lineas, medicion)

    agregar("")
    accuracy = reporte.get("accuracy_val")
    if accuracy and "top1" in accuracy:
        agregar(f"Accuracy top-1 en validación ({accuracy['n']} imágenes, no es el test)")
        agregar(_fila("top-1", f"{100 * accuracy['top1']:.2f} %   ({accuracy['segundos']:.1f} s, {accuracy['device']})"))
        ejemplo = accuracy["ejemplo"]
        agregar(_fila(
            "ejemplo val[0]",
            f"real {ejemplo['real_nombre']} ({ejemplo['real']})   "
            f"pred {ejemplo['pred_nombre']} ({ejemplo['pred']})   "
            f"confianza {ejemplo['confianza']:.2f}",
        ))
        top5 = ", ".join(f"{item['nombre']} {item['prob']:.2f}" for item in ejemplo["top5"])
        agregar(_fila("top-5", top5))
    elif accuracy and "error" in accuracy:
        agregar(f"Accuracy: no se pudo medir ({accuracy['error']})")
    else:
        agregar("Accuracy: no se midió en esta corrida")

    agregar("")
    agregar("Referencia publicada del enunciado (test, la cifra de la materia)")
    agregar(_fila("accuracy float", f"{100 * referencia['acc_float']:.2f} %"))
    agregar(_fila("accuracy int8", f"{100 * referencia['acc_int8']:.2f} %"))
    agregar(_fila("pesos .espdl", _kb(referencia["pesos_bytes"])))
    agregar(_fila("pico de activaciones", _kb(referencia["pico_activaciones_bytes"])))
    agregar(_fila("MACs", _millones(referencia["macs"])))
    agregar(_fila("score", "1.0000"))
    agregar("")
    agregar("Para cumplir un nivel hay que bajar el baseline publicado hasta:")
    for nivel in reporte["niveles"]:
        agregar(
            f"  {nivel['nombre']:<8} "
            f"pesos ≤ {_kb(nivel['pesos_max']):<10} "
            f"pico ≤ {_kb(nivel['activ_max']):<8} "
            f"MACs ≤ {_millones(nivel['macs_max']):<8} "
            f"acc int8 ≥ {100 * nivel['acc_min']:.0f} %"
        )
    pesos = referencia["pesos_bytes"]
    macs = referencia["macs"]
    bronce = reporte["niveles"][0]
    agregar(
        f"  Bronce pide como máximo el {100 * bronce['pesos_max'] / pesos:.0f}% de los pesos "
        f"y el {100 * bronce['macs_max'] / macs:.0f}% de los MACs."
    )
    agregar("")
    agregar("Esta corrida no reemplaza a evaluar.py.")
    agregar("El test no se usó. La latencia es de esta computadora en float32; el ESP32 corre int8.")
    return "\n".join(lineas)


def armar(cfg: dict, tamano: dict, perfil: dict, oficial: dict, latencia: list[dict], accuracy: dict | None) -> dict:
    reglas = cargar_reglas()
    return {
        "paso": "baseline_local",
        "descripcion": "ResNet-56 float32, sin compresión",
        "fecha": date.today().isoformat(),
        "origen": {"pth": str(PTH), "onnx": str(ONNX)},
        "cfg": jsonable(cfg),
        "maquina": maquina(),
        "tamano": tamano,
        "perfil": perfil,
        "estaticas_oficiales": oficial,
        "latencia_batch": latencia[0]["batch"] if latencia else None,
        "latencia": latencia,
        "accuracy_val": accuracy,
        "referencia_enunciado": reglas["base"],
        "niveles": reglas["niveles"],
    }


def guardar(reporte: dict, ruta_json: Path | None = None) -> Path:
    ruta_json = ruta_json or (RESULTADOS / "baseline_local.json")
    ruta_json.parent.mkdir(parents=True, exist_ok=True)
    ruta_json.write_text(json.dumps(reporte, indent=2, ensure_ascii=False) + "\n")
    ruta_json.with_suffix(".txt").write_text(texto_reporte(reporte) + "\n")
    return ruta_json
