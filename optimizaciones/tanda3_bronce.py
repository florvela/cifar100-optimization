"""Bronce con la primera etapa en 10 canales.

La de la tanda 2 se clavó en 60.3 % con 8 canales a 32×32. Subir esa
etapa a 10 canales deja el pico en 30 KB, todavía debajo de los 32 KB
de Bronce, y los MACs en 19.2 M, debajo de 30 M.
"""

from __future__ import annotations

NOMBRE = "bronce"
NIVEL = "bronce"
MACS_MAX = 30_000_000
PICO_MAX = 32_768
CFG = {
    "stem": (10, 1),
    "stages": [
        ("basic", 10, 4, 1, 1),
        ("basic", 20, 4, 2, 1),
        ("basic", 32, 4, 2, 1),
    ],
}
TECNICA = "destilación con la etapa de 32×32 en 10 canales, apuntando a Bronce"


def ejecutar(opciones: dict | None = None) -> dict:
    from optimizaciones.tanda2_comun import ejecutar_alumno
    return ejecutar_alumno(NOMBRE, CFG, TECNICA, NIVEL, MACS_MAX, PICO_MAX, opciones or {})
