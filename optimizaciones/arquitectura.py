"""Entrena desde cero una ResNet más corta y más angosta que el baseline.

No parte de los pesos del baseline. Sirve para ver cuánto bajan MACs
y pico de activaciones cuando la primera etapa tiene 8 canales en vez
de 16. Con pocas épocas la accuracy no es la definitiva: es la misma
red que después se entrena con destilación, para poder compararlas.
El test no se usa.
"""

from __future__ import annotations

from cifar100_opt.rutas import asegurar_tp_en_path
from optimizaciones.comun import CFG_CHICA, cerrar, entrenar, medir

NOMBRE = "arquitectura"
LR = 0.1


def construir_chica():
    asegurar_tp_en_path()
    from modelos import construir
    return construir(CFG_CHICA)


def ejecutar(opciones: dict | None = None) -> dict:
    opciones = opciones or {}
    epocas = int(opciones.get("epocas", 2))
    device = opciones.get("device", "cpu")
    print(f"\n=== {NOMBRE}: ResNet angosta desde cero, {epocas} épocas, sin teacher ===", flush=True)
    modelo = construir_chica()
    entrenamiento = entrenar(
        modelo, epocas=epocas, lr=LR, device=device,
        batch=int(opciones.get("batch", 64)), semilla=int(opciones.get("semilla", 0)),
    )
    medido = medir(modelo, NOMBRE, device=device)
    return cerrar({
        "nombre": NOMBRE,
        "tecnica": "ResNet más corta y de ancho 8-16-32, entrenada desde cero",
        "cfg": CFG_CHICA,
        "entrenamiento": entrenamiento,
        **medido,
    })


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from optimizaciones.comun import lanzar
    from optimizaciones.arquitectura import ejecutar as _ejecutar
    lanzar(_ejecutar)
