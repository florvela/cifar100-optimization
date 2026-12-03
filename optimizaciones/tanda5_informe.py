"""Dice si algún modelo de la tanda 5 entra en un nivel.

La accuracy es la de validación en float. El tamaño es parámetros ONNX
más 24 KB. No es el int8 del test ni el .espdl de evaluar.py: si acá
no entra, en la evaluación oficial tampoco. Si acá entra, todavía hay
que pasarlo por evaluar.py.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from cifar100_opt.clases import nombre_clase
from cifar100_opt.rutas import CACHE, REGLAS, asegurar_tp_en_path

OVERHEAD_BYTES = 24 * 1024


def _niveles() -> list[dict]:
    return json.loads(REGLAS.read_text())["niveles"]


def juzgar(fila: dict) -> dict:
    nombre = fila.get("nombre", "?")
    if fila.get("error") or not isinstance(fila.get("accuracy_val"), (int, float)):
        return {"nombre": nombre, "error": fila.get("error"), "entra": [], "recursos": []}
    params = fila.get("parametros_onnx") or fila.get("parametros_pytorch") or 0
    tam = int(params) + OVERHEAD_BYTES
    macs = int(fila.get("macs") or 0)
    pico = int(fila.get("pico_activaciones_bytes") or 0)
    acc = float(fila["accuracy_val"])
    recursos = []
    entra = []
    for nivel in _niveles():
        cabe = (
            macs <= nivel["macs_max"]
            and pico <= nivel["activ_max"]
            and tam <= nivel["pesos_max"]
        )
        if cabe:
            recursos.append(nivel["nombre"])
        if cabe and acc >= nivel["acc_min"]:
            entra.append(nivel["nombre"])
    return {
        "nombre": nombre,
        "accuracy_val": acc,
        "macs": macs,
        "pico_activaciones_bytes": pico,
        "tamano_estimado_bytes": tam,
        "recursos": recursos,
        "entra": entra,
    }


def informe(carpeta: Path) -> dict:
    carpeta = Path(carpeta)
    filas = json.loads((carpeta / "resumen.json").read_text())
    juzgados = [juzgar(fila) for fila in filas]
    texto = _tabla(juzgados)
    print(texto, flush=True)
    salida = {
        "nota": (
            "Accuracy de validación float y tamaño estimado (parámetros + 24 KB). "
            "No reemplaza a evaluar.py."
        ),
        "modelos": juzgados,
        "entran": [fila["nombre"] for fila in juzgados if fila["entra"]],
    }
    ruta = carpeta / "niveles.json"
    ruta.write_text(json.dumps(salida, indent=2, ensure_ascii=False) + "\n")
    print(f"Validación escrita en {ruta}", flush=True)
    if salida["entran"]:
        print("Entran, con esta medición: " + ", ".join(salida["entran"]), flush=True)
    else:
        print("Ningún modelo entra en un nivel con esta medición.", flush=True)
    return salida


def _tabla(filas: list[dict]) -> str:
    lineas = [
        f"{'modelo':28} {'val':7} {'MACs':8} {'pico':8} {'~KB':8} recursos / nivel",
    ]
    for fila in filas:
        if fila.get("error"):
            lineas.append(f"{fila['nombre']:28} {fila['error']}")
            continue
        lineas.append(
            f"{fila['nombre']:28} {100 * fila['accuracy_val']:6.2f}% "
            f"{fila['macs'] / 1e6:7.2f}M {fila['pico_activaciones_bytes'] / 1024:6.1f}KB "
            f"{fila['tamano_estimado_bytes'] / 1024:7.1f}  "
            f"{', '.join(fila['recursos']) or '-'}  ->  {', '.join(fila['entra']) or 'no entra'}"
        )
    return "\n".join(lineas)


def _elegidos(juzgados: list[dict]) -> list[str]:
    """El de mejor val de cada nivel, como máximo tres."""
    elegidos = []
    for nivel in ("Bronce", "Plata", "Oro"):
        candidatos = [fila for fila in juzgados if nivel in fila.get("entra", [])]
        if not candidatos:
            continue
        mejor = max(candidatos, key=lambda fila: fila["accuracy_val"])
        if mejor["nombre"] not in elegidos:
            elegidos.append(mejor["nombre"])
    return elegidos


def figura_los_que_entran(carpeta: Path, n: int = 4) -> Path | None:
    """Unas pocas imágenes de validación de los modelos que entran en un nivel."""
    import onnxruntime as ort

    carpeta = Path(carpeta)
    datos = json.loads((carpeta / "niveles.json").read_text())
    nombres = _elegidos(datos["modelos"])
    if not nombres:
        return None
    asegurar_tp_en_path()
    from datos import cargar_splits, normalizar

    CACHE.mkdir(parents=True, exist_ok=True)
    imagenes, etiquetas = cargar_splits(CACHE)["val"]
    n = min(n, len(etiquetas))
    crudas = imagenes[:n]
    reales = etiquetas[:n]
    entradas = normalizar(crudas).numpy()

    sesiones = []
    for nombre in nombres:
        ruta = carpeta / f"{nombre}.onnx"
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

    fig, ejes = plt.subplots(n, 1 + len(sesiones), figsize=(2.2 * (1 + len(sesiones)), 1.8 * n))
    if n == 1:
        ejes = np.array([ejes])
    for i in range(n):
        ejes[i, 0].imshow(crudas[i].permute(1, 2, 0).numpy())
        ejes[i, 0].set_title(f"real\n{nombre_clase(int(reales[i]))}", fontsize=8)
        ejes[i, 0].axis("off")
        for j, (nombre, _, _) in enumerate(sesiones):
            clase, prob, texto = predicciones[j][i]
            ax = ejes[i, j + 1]
            ax.imshow(crudas[i].permute(1, 2, 0).numpy())
            ax.axis("off")
            acierto = clase == int(reales[i])
            ax.set_title(
                f"{nombre}\n{texto} {prob:.2f}",
                fontsize=7,
                color="#1b7f3a" if acierto else "#9b2335",
            )
    fig.suptitle("Modelos que entran en un nivel", y=1.01)
    fig.tight_layout()
    ruta = carpeta / "predicciones_niveles.png"
    fig.savefig(ruta, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return ruta
