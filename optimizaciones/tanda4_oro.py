"""Oro: la misma ResNet-56, podada a 2-4-7 canales.

Es el recorte más chico que sigue debajo de 2 M de MACs. El pico queda
en 6 KB y los parámetros, con el overhead del .espdl, debajo de 64 KB.
"""

from __future__ import annotations

NOMBRE = "oro"
NIVEL = "oro"
ANCHO = (2, 4, 7)
MACS_MAX = 2_000_000
PICO_MAX = 16_384
EPOCAS = 90
TECNICA = "poda de canales de la ResNet-56 a 2-4-7 y fine-tuning, apuntando a Oro"


def ejecutar(opciones: dict | None = None) -> dict:
    from optimizaciones.tanda4_comun import ejecutar_poda
    return ejecutar_poda(NOMBRE, ANCHO, TECNICA, NIVEL, MACS_MAX, PICO_MAX, EPOCAS, opciones or {})
