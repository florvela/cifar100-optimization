"""ResNet de ancho 4-8-16. La red chica no puede ser Oro.

Oro pide como máximo 2 M de MACs y 16 KB de pico. La chica tiene 6.8 M
y 24 KB, y más épocas no cambian eso. Esta queda en 1.75 M y 12 KB.
La accuracy que hay que alcanzar es 52 %.
"""

from __future__ import annotations

NOMBRE = "oro"
NIVEL = "oro"
MACS_MAX = 2_000_000
PICO_MAX = 16_384
CFG = {
    "stem": (4, 1),
    "stages": [
        ("basic", 4, 2, 1, 1),
        ("basic", 8, 2, 2, 1),
        ("basic", 16, 2, 2, 1),
    ],
}
TECNICA = "destilación de una ResNet 4-8-16, apuntando a Oro"


def ejecutar(opciones: dict | None = None) -> dict:
    from optimizaciones.tanda2_comun import ejecutar_alumno
    return ejecutar_alumno(NOMBRE, CFG, TECNICA, NIVEL, MACS_MAX, PICO_MAX, opciones or {})
