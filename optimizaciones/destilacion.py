"""Entrena la misma red chica que `arquitectura`, con el baseline de teacher.

La pérdida es la del curso: alpha·T²·KL + (1−alpha)·cross-entropy,
con alpha 0.9 y T 4. El alumno no hereda pesos del baseline.
El test no se usa.
"""

from __future__ import annotations

from cifar100_opt.modelo import cargar_baseline
from optimizaciones.arquitectura import construir_chica
from optimizaciones.comun import CFG_CHICA, cerrar, entrenar, medir

NOMBRE = "destilacion"
LR = 0.1
ALPHA = 0.9
TEMPERATURA = 4.0


def ejecutar(opciones: dict | None = None) -> dict:
    opciones = opciones or {}
    epocas = int(opciones.get("epocas", 2))
    device = opciones.get("device", "cpu")
    print(
        f"\n=== {NOMBRE}: red chica con teacher ResNet-56, {epocas} épocas, "
        f"alpha {ALPHA}, T {TEMPERATURA} ===",
        flush=True,
    )
    teacher, _ = cargar_baseline()
    alumno = construir_chica()
    entrenamiento = entrenar(
        alumno, epocas=epocas, lr=LR, device=device,
        batch=int(opciones.get("batch", 64)), semilla=int(opciones.get("semilla", 0)),
        teacher=teacher, alpha=ALPHA, temperatura=TEMPERATURA,
    )
    medido = medir(alumno, NOMBRE, device=device)
    return cerrar({
        "nombre": NOMBRE,
        "tecnica": "knowledge distillation desde el baseline hacia la red chica",
        "cfg": CFG_CHICA,
        "alpha": ALPHA,
        "temperatura": TEMPERATURA,
        "entrenamiento": entrenamiento,
        **medido,
    })


if __name__ == "__main__":
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from optimizaciones.comun import lanzar
    from optimizaciones.destilacion import ejecutar as _ejecutar
    lanzar(_ejecutar)
