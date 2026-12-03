"""Bronce: la ResNet-56 del baseline, podada a 8-13-24 canales.

Siguen los 9 bloques por etapa. El primer ancho baja de 16 a 8, así que
el pico pasa de 48 KB a 24 KB. Queda en 23.6 M MACs, debajo de 30 M.
"""

from __future__ import annotations

NOMBRE = "bronce"
NIVEL = "bronce"
ANCHO = (8, 13, 24)
MACS_MAX = 30_000_000
PICO_MAX = 32_768
EPOCAS = 50
TECNICA = "poda de canales de la ResNet-56 a 8-13-24 y fine-tuning, apuntando a Bronce"


def ejecutar(opciones: dict | None = None) -> dict:
    from optimizaciones.tanda4_comun import ejecutar_poda
    return ejecutar_poda(NOMBRE, ANCHO, TECNICA, NIVEL, MACS_MAX, PICO_MAX, EPOCAS, opciones or {})
