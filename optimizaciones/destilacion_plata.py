"""La misma red chica de la primera tanda, entrenada muchas más épocas.

En 10 épocas llegó a 43.5 % de val. El gráfico ya entra en Plata y en
Bronce: 6.78 M MACs y 24 KB de pico. Lo que falta es accuracy. Plata
pide 62 % y Bronce 63 %. El archivo `.espdl` todavía no está medido.
"""

from __future__ import annotations

NOMBRE = "plata"
NIVEL = "plata"
MACS_MAX = 8_000_000
PICO_MAX = 24_576
CFG = {
    "stem": (8, 1),
    "stages": [
        ("basic", 8, 2, 1, 1),
        ("basic", 16, 2, 2, 1),
        ("basic", 32, 2, 2, 1),
    ],
}
TECNICA = "destilación larga de la red chica 8-16-32, apuntando a Plata"


def ejecutar(opciones: dict | None = None) -> dict:
    from optimizaciones.tanda2_comun import ejecutar_alumno
    return ejecutar_alumno(NOMBRE, CFG, TECNICA, NIVEL, MACS_MAX, PICO_MAX, opciones or {})
