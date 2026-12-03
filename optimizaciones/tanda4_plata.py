"""Plata: la misma ResNet-56, podada a 4-8-16 canales.

Con 4 canales en 32×32 el pico queda en 12 KB. Los MACs quedan en 7.94 M,
justo debajo de los 8 M de Plata.
"""

from __future__ import annotations

NOMBRE = "plata"
NIVEL = "plata"
ANCHO = (4, 8, 16)
MACS_MAX = 8_000_000
PICO_MAX = 24_576
EPOCAS = 70
TECNICA = "poda de canales de la ResNet-56 a 4-8-16 y fine-tuning, apuntando a Plata"


def ejecutar(opciones: dict | None = None) -> dict:
    from optimizaciones.tanda4_comun import ejecutar_poda
    return ejecutar_poda(NOMBRE, ANCHO, TECNICA, NIVEL, MACS_MAX, PICO_MAX, EPOCAS, opciones or {})
