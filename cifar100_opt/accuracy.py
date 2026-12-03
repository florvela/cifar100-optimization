"""Accuracy top-1 en el split de validación.

El test de 10 000 imágenes no se usa: el enunciado lo reserva para
evaluar.py. La primera corrida descarga CIFAR-100 al caché del proyecto.
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn

from cifar100_opt.clases import nombre_clase
from cifar100_opt.rutas import CACHE, asegurar_tp_en_path


def _ejemplo(modelo: nn.Module, imagen_uint8: torch.Tensor, etiqueta: int, device: torch.device) -> dict:
    asegurar_tp_en_path()
    from datos import normalizar

    with torch.inference_mode():
        logits = modelo(normalizar(imagen_uint8.unsqueeze(0)).to(device))
        probabilidad = torch.softmax(logits, dim=1)[0]
        valores, indices = torch.topk(probabilidad, 5)
    pred = int(indices[0])
    return {
        "real": int(etiqueta),
        "real_nombre": nombre_clase(int(etiqueta)),
        "pred": pred,
        "pred_nombre": nombre_clase(pred),
        "confianza": float(valores[0]),
        "top5": [
            {"clase": int(i), "nombre": nombre_clase(int(i)), "prob": float(p)}
            for p, i in zip(valores.tolist(), indices.tolist())
        ],
    }


def accuracy_val(
    modelo: nn.Module,
    n: int | None = None,
    batch: int = 128,
    device: str = "cpu",
) -> dict:
    asegurar_tp_en_path()
    from datos import batches, cargar_splits, normalizar

    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"  cargando CIFAR-100 (caché: {CACHE})", flush=True)
    imagenes, etiquetas = cargar_splits(CACHE)["val"]
    if n is not None:
        imagenes, etiquetas = imagenes[:n], etiquetas[:n]

    dispositivo = torch.device(device)
    modelo.to(dispositivo).eval()
    ejemplo = _ejemplo(modelo, imagenes[0], int(etiquetas[0]), dispositivo)

    entradas = normalizar(imagenes)
    correctos = 0
    total = len(etiquetas)
    inicio = time.perf_counter()
    vistos = 0
    with torch.inference_mode():
        for paso, (lote_x, lote_y) in enumerate(batches(entradas, etiquetas, batch, shuffle=False), start=1):
            lote_x = lote_x.to(dispositivo)
            lote_y = lote_y.to(dispositivo)
            correctos += int((modelo(lote_x).argmax(1) == lote_y).sum())
            vistos += len(lote_y)
            if paso % 5 == 0 or vistos == total:
                print(f"  val {vistos}/{total}  acc {correctos / vistos:.4f}", flush=True)
    modelo.to("cpu")

    return {
        "split": "val",
        "n": int(total),
        "top1": correctos / total,
        "device": str(dispositivo),
        "batch": batch,
        "segundos": round(time.perf_counter() - inicio, 2),
        "ejemplo": ejemplo,
    }
