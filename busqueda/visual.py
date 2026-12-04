"""Imágenes de validación de los modelos que entraron en un nivel."""

from __future__ import annotations

import os
from pathlib import Path

# Colab deja MPLBACKEND=matplotlib_inline; el venv 3.11 no lo tiene.
os.environ["MPLBACKEND"] = "Agg"

import matplotlib.pyplot as plt
import numpy as np
import torch

from cifar100_opt.clases import nombre_clase
from cifar100_opt.rutas import CACHE, asegurar_tp_en_path


def figura_niveles(carpeta: Path, n: int = 4) -> Path | None:
    import onnxruntime as ort

    onxes = []
    for nivel in ("bronce", "plata", "oro"):
        for ruta in sorted((carpeta / nivel).glob("*.onnx")):
            onxes.append((f"{nivel}/{ruta.stem}", ruta))
    if not onxes:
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
    for nombre, ruta in onxes[:3]:
        sesion = ort.InferenceSession(str(ruta), providers=["CPUExecutionProvider"])
        sesiones.append((nombre, sesion, sesion.get_inputs()[0].name))

    preds = []
    for _, sesion, entrada in sesiones:
        fila = []
        for i in range(n):
            logits = sesion.run(None, {entrada: entradas[i:i + 1]})[0][0]
            probs = torch.softmax(torch.from_numpy(logits), 0)
            clase = int(probs.argmax())
            fila.append((clase, float(probs[clase]), nombre_clase(clase)))
        preds.append(fila)

    fig, ejes = plt.subplots(n, 1 + len(sesiones), figsize=(2.2 * (1 + len(sesiones)), 1.8 * n))
    if n == 1:
        ejes = np.array([ejes])
    for i in range(n):
        ejes[i, 0].imshow(crudas[i].permute(1, 2, 0).numpy())
        ejes[i, 0].set_title(f"real\n{nombre_clase(int(reales[i]))}", fontsize=8)
        ejes[i, 0].axis("off")
        for j, (nombre, _, _) in enumerate(sesiones):
            clase, prob, texto = preds[j][i]
            ax = ejes[i, j + 1]
            ax.imshow(crudas[i].permute(1, 2, 0).numpy())
            ax.axis("off")
            ax.set_title(
                f"{nombre}\n{texto} {prob:.2f}",
                fontsize=7,
                color="#1b7f3a" if clase == int(reales[i]) else "#9b2335",
            )
    fig.suptitle("Modelos que entraron en un nivel", y=1.01)
    fig.tight_layout()
    ruta = carpeta / "predicciones_niveles.png"
    fig.savefig(ruta, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return ruta
