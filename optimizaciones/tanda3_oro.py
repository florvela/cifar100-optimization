"""Oro que baja a 16×16 en la primera convolución.

La de 4 canales a 32×32 se frenó en 37 %. Con stride 2 el mapa grande
desaparece y los canales pueden ser 8-16-24. El pico queda en 6 KB y
los MACs en 1.78 M, los dos debajo de Oro.
"""

from __future__ import annotations

NOMBRE = "oro"
NIVEL = "oro"
MACS_MAX = 2_000_000
PICO_MAX = 16_384
CFG = {
    "stem": (8, 2),
    "stages": [
        ("basic", 8, 3, 1, 1),
        ("basic", 16, 2, 2, 1),
        ("basic", 24, 2, 2, 1),
    ],
}
TECNICA = "destilación con stem stride 2 y ancho 8-16-24, apuntando a Oro"


def ejecutar(opciones: dict | None = None) -> dict:
    from optimizaciones.tanda2_comun import ejecutar_alumno
    return ejecutar_alumno(NOMBRE, CFG, TECNICA, NIVEL, MACS_MAX, PICO_MAX, opciones or {})
