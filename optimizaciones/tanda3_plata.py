"""Plata con la última etapa más ancha.

La de la tanda 2 (8-16-32) llegó a 54.8 % y el pico ya está en 24 KB,
así que la etapa de 32×32 sigue en 8 canales. El lugar libre está en
los mapas de 8×8: ahí la etapa pasa de 32 a 40 canales. Queda en
7.86 M MACs, debajo de los 8 M.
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
        ("basic", 40, 2, 2, 1),
    ],
}
TECNICA = "destilación con la etapa de 8×8 en 40 canales, apuntando a Plata"


def ejecutar(opciones: dict | None = None) -> dict:
    from optimizaciones.tanda2_comun import ejecutar_alumno
    return ejecutar_alumno(NOMBRE, CFG, TECNICA, NIVEL, MACS_MAX, PICO_MAX, opciones or {})
