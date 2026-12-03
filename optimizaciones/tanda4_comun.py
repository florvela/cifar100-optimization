"""Fine-tuning de una ResNet-56 podada.

El alumno es el baseline con menos canales. El teacher es el baseline
entero. No se agregan bloques ni se parte de las redes de las tandas 2 y 3.
"""

from __future__ import annotations

from cifar100_opt.modelo import cargar_baseline
from optimizaciones.tanda2_comun import chequear_presupuesto
from optimizaciones.tanda4_poda import recortar

TEMPERATURA = 4.0
ALPHA = 0.5
LR = 1e-2


def epocas_pedidas(opciones: dict, propias: int) -> int:
    pedidas = int(opciones.get("epocas") or 0)
    return pedidas if pedidas > 0 else propias


def ejecutar_poda(
    nombre: str,
    anchos: tuple[int, int, int],
    tecnica: str,
    nivel: str,
    macs_max: int,
    pico_max: int,
    epocas_propias: int,
    opciones: dict,
) -> dict:
    from optimizaciones.comun import cerrar, entrenar, medir

    opciones = opciones or {}
    epocas = epocas_pedidas(opciones, epocas_propias)
    device = opciones.get("device", "cpu")
    print(f"\n=== {nombre}: {tecnica}. {epocas} épocas ===", flush=True)
    alumno, info = recortar(anchos)
    chequear_presupuesto(alumno, macs_max, pico_max)
    teacher, _ = cargar_baseline()
    entrenamiento = entrenar(
        alumno, epocas=epocas, lr=LR, device=device,
        batch=int(opciones.get("batch", 64)), semilla=int(opciones.get("semilla", 0)),
        teacher=teacher, alpha=ALPHA, temperatura=TEMPERATURA,
    )
    medido = medir(alumno, nombre, device=device)
    return cerrar({
        "nombre": nombre,
        "tecnica": tecnica,
        "nivel_objetivo": nivel,
        "anchos": anchos,
        "poda": info,
        "alpha": ALPHA,
        "temperatura": TEMPERATURA,
        "lr": LR,
        "arranque": "filtros de la ResNet-56 baseline",
        "entrenamiento": entrenamiento,
        **medido,
    })
