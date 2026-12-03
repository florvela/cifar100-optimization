"""ResNet del mismo ancho que la chica, con el doble de bloques.

Sigue en 24 KB de pico. Los MACs suben a unos 13.9 M, adentro de Bronce
(30 M) y afuera de Plata (8 M). Sirve si la red de Plata no llega al 63 %.
"""

from __future__ import annotations

NOMBRE = "bronce"
NIVEL = "bronce"
MACS_MAX = 30_000_000
PICO_MAX = 32_768
CFG = {
    "stem": (8, 1),
    "stages": [
        ("basic", 8, 4, 1, 1),
        ("basic", 16, 4, 2, 1),
        ("basic", 32, 4, 2, 1),
    ],
}
TECNICA = "destilación de una ResNet 8-16-32 más profunda, apuntando a Bronce"


def ejecutar(opciones: dict | None = None) -> dict:
    from optimizaciones.tanda2_comun import ejecutar_alumno
    return ejecutar_alumno(NOMBRE, CFG, TECNICA, NIVEL, MACS_MAX, PICO_MAX, opciones or {})
