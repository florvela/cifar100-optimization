"""Barrido de la tanda 5. Siempre la ResNet-56, 9 bloques por etapa.

Cada fila parte de los filtros del baseline. `fraccion` poda canales
intermedios del bloque (la salida de la etapa no cambia, así el pico
sigue igual). `tucker` parte las 3×3 que quedan. `qat` es el análogo,
sin esp-ppq, de lo que publican Espressif (TQT) y el paper de ResNet
podada + cuantización: después del fine-tuning los pesos se proyectan
a int8 simétrico por canal y se ajustan unas épocas más.

Los anchos de esta lista ya fueron medidos y entran en MACs, pico y
tamaño estimado de al menos un nivel. No se agregan bloques.
"""

from __future__ import annotations

RECETAS: list[dict] = [
    # Bronce: la etapa de 32×32 se queda cerca de 10 canales.
    {"nombre": "b_10-12-24_e40", "anchos": (10, 12, 24), "fraccion": 0.0, "tucker": None, "epocas": 40, "alpha": 0.5, "qat": False},
    {"nombre": "b_10-12-24_e70", "anchos": (10, 12, 24), "fraccion": 0.0, "tucker": None, "epocas": 70, "alpha": 0.5, "qat": False},
    {"nombre": "b_8-14-22_e40", "anchos": (8, 14, 22), "fraccion": 0.0, "tucker": None, "epocas": 40, "alpha": 0.5, "qat": False},
    {"nombre": "b_8-13-24_e80", "anchos": (8, 13, 24), "fraccion": 0.0, "tucker": None, "epocas": 80, "alpha": 0.5, "qat": False},
    {"nombre": "b_10-16-32_i50_e40", "anchos": (10, 16, 32), "fraccion": 0.5, "tucker": None, "epocas": 40, "alpha": 0.5, "qat": False},
    {"nombre": "b_10-14-24_i30_e40", "anchos": (10, 14, 24), "fraccion": 0.3, "tucker": None, "epocas": 40, "alpha": 0.5, "qat": False},
    {"nombre": "b_10-16-32_t50_e40", "anchos": (10, 16, 32), "fraccion": 0.0, "tucker": 0.5, "epocas": 40, "alpha": 0.5, "qat": False},
    {"nombre": "b_8-16-32_i70_e40", "anchos": (8, 16, 32), "fraccion": 0.7, "tucker": None, "epocas": 40, "alpha": 0.5, "qat": False},
    {"nombre": "b_8-16-32_t25_e40", "anchos": (8, 16, 32), "fraccion": 0.0, "tucker": 0.25, "epocas": 40, "alpha": 0.5, "qat": False},
    {"nombre": "b_6-12-24_e40", "anchos": (6, 12, 24), "fraccion": 0.0, "tucker": None, "epocas": 40, "alpha": 0.5, "qat": False},
    {"nombre": "b_10-12-24_a90_e40", "anchos": (10, 12, 24), "fraccion": 0.0, "tucker": None, "epocas": 40, "alpha": 0.9, "qat": False},
    {"nombre": "b_10-12-24_a0_e40", "anchos": (10, 12, 24), "fraccion": 0.0, "tucker": None, "epocas": 40, "alpha": 0.0, "qat": False},
    {"nombre": "b_10-12-24_qat_e40", "anchos": (10, 12, 24), "fraccion": 0.0, "tucker": None, "epocas": 40, "alpha": 0.5, "qat": True},
    # Plata: pico de 24 KB o menos y menos de 8 M MACs.
    {"nombre": "p_8-16-24_i70_e40", "anchos": (8, 16, 24), "fraccion": 0.7, "tucker": None, "epocas": 40, "alpha": 0.5, "qat": False},
    {"nombre": "p_8-16-24_i70_e70", "anchos": (8, 16, 24), "fraccion": 0.7, "tucker": None, "epocas": 70, "alpha": 0.5, "qat": False},
    {"nombre": "p_8-16-32_i50_t50_e40", "anchos": (8, 16, 32), "fraccion": 0.5, "tucker": 0.5, "epocas": 40, "alpha": 0.5, "qat": False},
    {"nombre": "p_4-8-16_e50", "anchos": (4, 8, 16), "fraccion": 0.0, "tucker": None, "epocas": 50, "alpha": 0.5, "qat": False},
    {"nombre": "p_4-8-16_e80", "anchos": (4, 8, 16), "fraccion": 0.0, "tucker": None, "epocas": 80, "alpha": 0.5, "qat": False},
    {"nombre": "p_6-12-24_t50_e40", "anchos": (6, 12, 24), "fraccion": 0.0, "tucker": 0.5, "epocas": 40, "alpha": 0.5, "qat": False},
    {"nombre": "p_8-16-24_i70_qat_e40", "anchos": (8, 16, 24), "fraccion": 0.7, "tucker": None, "epocas": 40, "alpha": 0.5, "qat": True},
    # Oro: pico de 16 KB o menos y menos de 2 M MACs.
    {"nombre": "o_5-10-20_i70_t50_e50", "anchos": (5, 10, 20), "fraccion": 0.7, "tucker": 0.5, "epocas": 50, "alpha": 0.5, "qat": False},
    {"nombre": "o_5-10-20_i70_t50_e80", "anchos": (5, 10, 20), "fraccion": 0.7, "tucker": 0.5, "epocas": 80, "alpha": 0.5, "qat": False},
    {"nombre": "o_2-4-7_e70", "anchos": (2, 4, 7), "fraccion": 0.0, "tucker": None, "epocas": 70, "alpha": 0.5, "qat": False},
    {"nombre": "o_2-4-8_i30_e50", "anchos": (2, 4, 8), "fraccion": 0.3, "tucker": None, "epocas": 50, "alpha": 0.5, "qat": False},
    {"nombre": "o_4-8-16_i50_t50_e50", "anchos": (4, 8, 16), "fraccion": 0.5, "tucker": 0.5, "epocas": 50, "alpha": 0.5, "qat": False},
    {"nombre": "o_2-5-8_i30_e50", "anchos": (2, 5, 8), "fraccion": 0.3, "tucker": None, "epocas": 50, "alpha": 0.5, "qat": False},
    {"nombre": "o_5-10-20_i70_t50_qat_e50", "anchos": (5, 10, 20), "fraccion": 0.7, "tucker": 0.5, "epocas": 50, "alpha": 0.5, "qat": True},
]
