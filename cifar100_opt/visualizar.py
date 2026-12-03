"""Gráficos y predicciones de una corrida de optimización.

Lee los `.onnx` y el `resumen.json` de una carpeta de
`resultados/optimizaciones/`. No usa el test.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from cifar100_opt.clases import nombre_clase
from cifar100_opt.rutas import CACHE, ONNX, REGLAS, RESULTADOS, asegurar_tp_en_path

ORDEN = ("baseline", "cuantizacion", "poda", "factorizacion", "arquitectura", "destilacion")


def corridas() -> list[Path]:
    base = RESULTADOS / "optimizaciones"
    if not base.is_dir():
        return []
    return sorted(p for p in base.iterdir() if p.is_dir() and (p / "resumen.json").is_file())


def cargar_resumen(carpeta: Path) -> list[dict]:
    datos = json.loads((Path(carpeta) / "resumen.json").read_text())
    return [fila for fila in datos if "error" not in fila and fila.get("accuracy_val") is not None]


def referencia_baseline() -> dict:
    reglas = json.loads(REGLAS.read_text())["base"]
    ref = {
        "nombre": "baseline",
        "macs": reglas["macs"],
        "pico_activaciones_bytes": reglas["pico_activaciones_bytes"],
        "accuracy_val": reglas["acc_float"],
        "latencia_ms": None,
        "onnx_bytes": ONNX.stat().st_size if ONNX.is_file() else None,
        "parametros_pytorch": reglas["parametros"],
        "accuracy_es": "test float publicado",
    }
    local = RESULTADOS / "baseline_local.json"
    if local.is_file():
        medido = json.loads(local.read_text())
        acc = medido.get("accuracy_val") or {}
        if isinstance(acc, dict) and acc.get("top1") is not None:
            ref["accuracy_val"] = acc["top1"]
            ref["accuracy_es"] = "val local"
        for latencia in medido.get("latencia") or []:
            if latencia.get("device") == "cpu":
                ref["latencia_ms"] = latencia.get("ms_por_imagen")
    return ref


def filas_para_graficar(carpeta: Path) -> list[dict]:
    filas = [referencia_baseline()]
    vistos = {"baseline"}
    for fila in cargar_resumen(carpeta):
        if fila["nombre"] in vistos:
            continue
        vistos.add(fila["nombre"])
        filas.append(fila)
    return filas


def _niveles() -> list[dict]:
    return json.loads(REGLAS.read_text())["niveles"]


def graficar(carpeta: Path) -> list[Path]:
    """Guarda los PNG en `resultados/visualizaciones/<corrida>/`."""
    carpeta = Path(carpeta)
    filas = filas_para_graficar(carpeta)
    if len(filas) < 2:
        raise FileNotFoundError(f"No hay modelos medidos en {carpeta}")
    destino = RESULTADOS / "visualizaciones" / carpeta.name
    destino.mkdir(parents=True, exist_ok=True)
    nombres = [f["nombre"] for f in filas]
    niveles = _niveles()
    paths = [
        _barras(destino / "accuracy.png", nombres, [100 * f["accuracy_val"] for f in filas],
                "Accuracy (%)", "Accuracy", [100 * n["acc_min"] for n in niveles],
                [n["nombre"] for n in niveles]),
        _barras(destino / "macs.png", nombres, [f["macs"] / 1e6 for f in filas],
                "MACs (millones)", "MACs por imagen", [n["macs_max"] / 1e6 for n in niveles],
                [n["nombre"] for n in niveles]),
        _barras(destino / "activaciones.png", nombres,
                [(f.get("pico_activaciones_bytes") or 0) / 1024 for f in filas],
                "Pico de activaciones (KB)", "Pico de activaciones",
                [n["activ_max"] / 1024 for n in niveles], [n["nombre"] for n in niveles]),
        _dispersion(destino / "accuracy_vs_macs.png", filas),
    ]
    latencias = [f.get("latencia_ms") for f in filas]
    if any(valor is not None for valor in latencias):
        paths.append(_barras(
            destino / "latencia.png", nombres, [valor or 0 for valor in latencias],
            "Latencia (ms por imagen)", "Latencia", [], [],
        ))
    return paths


def _barras(ruta: Path, nombres, valores, ylabel, titulo, limites, etiquetas) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(nombres, valores, color="#3d5a80")
    for limite, etiqueta in zip(limites, etiquetas):
        ax.axhline(limite, linestyle="--", linewidth=1, label=f"{etiqueta} {limite:g}")
    if limites:
        ax.legend(frameon=False)
    ax.set_ylabel(ylabel)
    ax.set_title(titulo)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    return ruta


def _dispersion(ruta: Path, filas: list[dict]) -> Path:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    ax.axvspan(0.05, 2, color="#f4e1c1", label="Oro ≤ 2 M")
    ax.axvspan(2, 8, color="#e6e6e6", label="Plata ≤ 8 M")
    ax.axvspan(8, 30, color="#f3d6c6", label="Bronce ≤ 30 M")
    xs = [fila["macs"] / 1e6 for fila in filas]
    for fila, x in zip(filas, xs):
        ax.scatter(x, 100 * fila["accuracy_val"], s=60)
        ax.annotate(fila["nombre"], (x, 100 * fila["accuracy_val"]),
                    textcoords="offset points", xytext=(6, 4), fontsize=8)
    if min(xs) > 0 and max(xs) / min(xs) > 8:
        ax.set_xscale("log")
    ax.set_xlabel("MACs (millones)")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy contra MACs")
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(ruta, dpi=140)
    plt.close(fig)
    return ruta


def modelos_onnx(carpeta: Path) -> list[tuple[str, Path]]:
    carpeta = Path(carpeta)
    encontrados = {ruta.stem: ruta for ruta in carpeta.glob("*.onnx")}
    salida = [("baseline", ONNX)] if ONNX.is_file() else []
    ya = {nombre for nombre, _ in salida}
    for nombre in ORDEN:
        if nombre in encontrados and nombre not in ya:
            salida.append((nombre, encontrados.pop(nombre)))
            ya.add(nombre)
    for nombre in sorted(encontrados):
        salida.append((nombre, encontrados[nombre]))
    return salida


def figura_predicciones(carpeta: Path, n: int = 10) -> Path:
    """Las mismas n imágenes de validación por cada modelo exportado."""
    import onnxruntime as ort

    asegurar_tp_en_path()
    from datos import cargar_splits, normalizar

    CACHE.mkdir(parents=True, exist_ok=True)
    imagenes, etiquetas = cargar_splits(CACHE)["val"]
    n = min(n, len(etiquetas))
    crudas = imagenes[:n]
    reales = etiquetas[:n]
    entradas = normalizar(crudas).numpy()
    modelos = modelos_onnx(carpeta)
    if not modelos:
        raise FileNotFoundError(f"No hay archivos .onnx en {carpeta}")

    sesiones = []
    for nombre, ruta in modelos:
        sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
        sesiones.append((nombre, sesion, sesion.get_inputs()[0].name))

    predicciones = []
    for _, sesion, entrada in sesiones:
        fila = []
        for i in range(n):
            logits = sesion.run(None, {entrada: entradas[i:i + 1]})[0][0]
            probs = torch.softmax(torch.from_numpy(logits), 0)
            clase = int(probs.argmax())
            fila.append((clase, float(probs[clase]), nombre_clase(clase)))
        predicciones.append(fila)

    fig, ejes = plt.subplots(n, 1 + len(modelos), figsize=(2.1 * (1 + len(modelos)), 1.7 * n))
    if n == 1:
        ejes = np.array([ejes])
    for i in range(n):
        ejes[i, 0].imshow(crudas[i].permute(1, 2, 0).numpy())
        ejes[i, 0].set_title(f"real\n{nombre_clase(int(reales[i]))}", fontsize=8)
        ejes[i, 0].axis("off")
        for j, (nombre, _) in enumerate(modelos):
            clase, prob, texto = predicciones[j][i]
            ax = ejes[i, j + 1]
            ax.imshow(crudas[i].permute(1, 2, 0).numpy())
            ax.axis("off")
            acierto = clase == int(reales[i])
            ax.set_title(f"{nombre}\n{texto} {prob:.2f}", fontsize=8, color="#1b7f3a" if acierto else "#9b2335")
    fig.suptitle("Misma imagen por cada modelo", y=1.01)
    fig.tight_layout()
    destino = RESULTADOS / "visualizaciones" / Path(carpeta).name
    destino.mkdir(parents=True, exist_ok=True)
    ruta = destino / "predicciones.png"
    fig.savefig(ruta, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return ruta
