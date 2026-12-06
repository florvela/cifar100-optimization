"""Arquitecturas candidatas del intento 2, dirigidas a entrar en un nivel.

Cada candidato es un `cfg` declarativo (lo entiende `curso/modelos.construir`) +
una receta de entrenamiento. No se escriben clases nuevas: todo sale de los
bloques `ir`/`dws`/`basic` que ya existen en `curso/modelos.py`.

Formato de `cfg`:
    {"stem": (canales, stride),
     "stages": [(tipo, canales, n_bloques, stride, expansion), ...]}

Umbrales de los niveles (de `curso/reglas.json`):
    Bronce: pesos<=160KB, pico<=32KB, MACs<=30M, acc_int8>=0.63
    Plata : pesos<=128KB, pico<=24KB, MACs<= 8M, acc_int8>=0.62
    Oro   : pesos<= 64KB, pico<=16KB, MACs<= 2M, acc_int8>=0.52

DISEÑO (medido con evaluar.py, sin entrenar, para fijar el presupuesto ANTES de
gastar GPU — cada candidato ya CABE estructuralmente en su nivel; lo único que
queda abierto es la accuracy, que la decide el entrenamiento):

  cand  camino  params  pesosKB  picoKB  MACsM   cabe en
  BP    A(ir)    121772   151.4    20.0   1.92   Bronce
  P1    A(ir)     87284   116.5    16.0   1.39   Bronce + Plata
  BRN   B(basic) 101148   137.9    12.0   6.42   Bronce
  O1    A(dws)    36116    54.8     7.0   0.43   Bronce + Plata + Oro

Claves aprendidas midiendo:
  - El pico lo dominan las capas a 32x32/16x16 → stem stride 2 (32→16) y además
    stage1 con stride 2 (→8x8): así el ensanche del bloque `ir` ocurre a baja
    resolución y el pico cae a 12–20 KB (vs 42–48 KB sin downsamplear).
  - En `ir` los params crecen ~cuadrático con los canales (1x1 expand/project),
    por eso los canales finales se mantienen moderados (≤88) para no pasarse de
    peso. El `.espdl` agrega ~30–40 KB de overhead sobre (1 byte × params).
  - Sobra MUCHO presupuesto de MACs (se usan 1–6 M de los 30 M de Bronce). Si la
    accuracy queda corta, hay margen para ensanchar / downsamplear menos
    (subiendo el pico hasta 32 KB) o sumar bloques, sin romper el peso.

Un modelo que CABE en un nivel estricto y además llega a la accuracy de uno más
laxo entra en AMBOS (los niveles son independientes). Por eso P1 (cabe en Plata)
se prueba también como Bronce, y O1 (cabe en Oro) como los tres.
"""

from __future__ import annotations

# Receta base: entrenar desde cero con KD por features (FitNets) desde el baseline.
# lr alto + OneCycle como el baseline del curso; alpha/beta como en tanda2.
_RECETA_SCRATCH = {
    "lr": 0.1,
    "alpha": 0.5,        # peso de la KD por logits (T=4)
    "beta_hint": 0.1,    # peso de la KD por features (MSE sobre el GAP)
    "temperatura": 4.0,
    "use_features": True,
    "paciencia": 15,
    "max_epocas": 120,
}


def _receta(**cambios):
    r = dict(_RECETA_SCRATCH)
    r.update(cambios)
    return r


# Orden: primero los de Bronce (es el aprobado). Plata/Oro después.
CANDIDATOS: list[dict] = [
    # ---------------- Bronce (ancla: = aprueba) ----------------
    # Camino A (ir), con más capacidad. 151KB / 20KB / 1.92M → cabe en Bronce.
    {
        "nombre": "bronce_ir",
        "nivel": "bronce",
        "camino": "A",
        "cfg": {
            "stem": (20, 2),                    # 32 -> 16
            "stages": [
                ("ir", 28, 2, 2, 3),            # 16 -> 8
                ("ir", 56, 2, 2, 3),            # 8 -> 4
                ("ir", 88, 2, 2, 3),            # 4 -> 2
            ],
        },
        "receta": _receta(),
    },
    # Camino B (ResNet basic angosta). 138KB / 12KB / 6.42M → cabe en Bronce.
    # Los bloques basic rinden distinto que ir a igual tamaño: red de seguridad.
    {
        "nombre": "bronce_resnet",
        "nivel": "bronce",
        "camino": "B",
        "cfg": {
            "stem": (16, 2),                    # 32 -> 16
            "stages": [
                ("basic", 16, 3, 1, 1),         # 16x16
                ("basic", 24, 3, 2, 1),         # 8x8
                ("basic", 32, 3, 2, 1),         # 4x4
            ],
        },
        "receta": _receta(),
    },
    # Bronce V4: MISMA capacidad que bronce_ir (125k params, 155KB) pero menos
    # downsampling → stage2 a 8x8 y termina en 4x4 (vs 2x2). Usa el margen de MACs
    # (1.92M→4.39M de 30M) y pico (20→24.5KB de 32KB) para ganar resolución sin
    # subir los pesos (el stride no cambia los parámetros). Strict-improvement
    # sobre exp6. Medido con --rapido: 155KB / 24.5KB / 4.39M → cabe en Bronce.
    {
        "nombre": "bronce_r4",
        "nivel": "bronce",
        "camino": "A",
        "cfg": {
            "stem": (20, 2),                    # 32 -> 16
            "stages": [
                ("ir", 28, 2, 2, 3),            # 16 -> 8
                ("ir", 56, 2, 1, 3),            # 8x8  (sin downsample: más cómputo/resolución)
                ("ir", 88, 2, 2, 3),            # 8 -> 4
            ],
        },
        "receta": _receta(),
    },
    # Bronce V7: termina en 8x8 (topología clásica de CIFAR, donde está la
    # accuracy), con expansión 2 para que el ensanche a 8x8 no pase el pico.
    # 106k params / 136KB / 30KB / 6.30M → cabe en Bronce. Más resolución que V4
    # a costa de ~15% menos params. Respaldo si V4 no cruza 63%.
    {
        "nombre": "bronce_r8",
        "nivel": "bronce",
        "camino": "A",
        "cfg": {
            "stem": (24, 2),                    # 32 -> 16
            "stages": [
                ("ir", 32, 2, 2, 2),            # 16 -> 8
                ("ir", 64, 2, 1, 2),            # 8x8
                ("ir", 96, 2, 1, 2),            # 8x8  (termina en 8x8)
            ],
        },
        "receta": _receta(),
    },
    # Plata: bronce_r4 achicado. Misma topología de resolución (stage2 a 8x8,
    # termina en 4x4) que dio 65.67% en Bronce, pero con canales más chicos para
    # entrar en Plata. Medido cuantizando sin entrenar (scripts/chequeo_arqui.py):
    # 124.8KB / 18KB / 3.24M → cabe en Plata (y en Bronce). stage2 con expansión 2
    # para mantener el pico bajo. Es el más grande que entra en Plata (98k params);
    # con +3.67pt de colchón sobre la barra (62%), el achique debería sobrarle.
    {
        "nombre": "plata_r4",
        "nivel": "plata",
        "camino": "A",
        "cfg": {
            "stem": (18, 2),                    # 32 -> 16
            "stages": [
                ("ir", 26, 2, 2, 3),            # 16 -> 8
                ("ir", 52, 2, 1, 2),            # 8x8  (resolución; exp2 para el pico)
                ("ir", 80, 2, 2, 3),            # 8 -> 4
            ],
        },
        "receta": _receta(),
    },
    # ---------------- Plata (stretch) — también intenta Bronce ----------------
    # 116KB / 16KB / 1.39M → cabe en Plata Y Bronce. Si llega a 63% entra en los dos.
    {
        "nombre": "plata_ir",
        "nivel": "plata",
        "camino": "A",
        "cfg": {
            "stem": (16, 2),                    # 32 -> 16
            "stages": [
                ("ir", 24, 2, 2, 3),            # 16 -> 8
                ("ir", 48, 2, 2, 3),            # 8 -> 4
                ("ir", 72, 2, 2, 3),            # 4 -> 2
            ],
        },
        "receta": _receta(),
    },
    # Oro: plata_r4 achicado ~a la mitad. Misma topología de resolución (stage2 a
    # 8x8, termina en 4x4) con canales chicos (18/36/52) y expansión 2 en todo.
    # Medido exacto (scripts/chequeo_arqui.py --pesos): 63.7KB / 12KB / 1.35M → el
    # más grande que entra en Oro (37k params). Acá lo que aprieta es el peso
    # (<=64KB); pico y MACs sobran. La barra de accuracy (52%) es baja vs lo que
    # venimos logrando, así que el margen debería alcanzar.
    {
        "nombre": "oro_r4",
        "nivel": "oro",
        "camino": "A",
        "cfg": {
            "stem": (16, 2),                    # 32 -> 16
            "stages": [
                ("ir", 18, 2, 2, 2),            # 16 -> 8
                ("ir", 36, 2, 1, 2),            # 8x8  (resolución)
                ("ir", 52, 2, 2, 2),            # 8 -> 4
            ],
        },
        "receta": _receta(),
    },
    # ---------------- Oro (stretch) — también intenta Bronce/Plata ----------------
    # 55KB / 7KB / 0.43M → cabe en los TRES niveles. KD más suave: la destilación
    # puede restarle a modelos muy chicos (pista del enunciado ~ -3 pts).
    {
        "nombre": "oro_dws",
        "nivel": "oro",
        "camino": "A",
        "cfg": {
            "stem": (16, 2),                    # 32 -> 16
            "stages": [
                ("dws", 32, 2, 2, 1),           # 16 -> 8
                ("dws", 64, 2, 2, 1),           # 8 -> 4
                ("dws", 96, 2, 2, 1),           # 4 -> 2
            ],
        },
        "receta": _receta(alpha=0.3, beta_hint=0.05),
    },
]
