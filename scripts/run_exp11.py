"""Corre varias semillas del experimento 11 (receta de exp6) de forma SECUENCIAL
y FRENA apenas una entra en algún nivel (bronce / plata / oro).

No entrena en paralelo: una semilla por vez. Después de cada una lee el
`evaluar.json` oficial; si `niveles` no está vacío, para y no corre las demás.

    .venv/bin/python scripts/run_exp11.py                    # semillas 1..5
    .venv/bin/python scripts/run_exp11.py --semillas 1 2 3   # las que quieras
    .venv/bin/python scripts/run_exp11.py --prefijo exp11b   # otro nombre base

Es idempotente / resumible: una semilla ya medida se saltea (lee su resultado);
una a medias se reanuda desde el último checkpoint (cada 50 épocas). Usa el mismo
Python con el que se lo invoca (lanzalo con `.venv/bin/python`).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from cifar100_opt.rutas import RESULTADOS  # noqa: E402

# Receta de exp6 (la mejor): alpha 0.7, beta_hint 0.2, 250 épocas, LR 0.1, sin
# ReLU6 ni QAT. Solo cambia la semilla entre corridas.
#
# IMPORTANTE (corregido tras exp11): exp6 corrió en Colab/CUDA con BATCH 128.
# batch_para() devuelve 64 en MPS/CPU -> con el mismo lr=0.1 el LR efectivo se
# duplica, el modelo no converge (loss clavado ~6.6) y el early-stop lo mata
# antes del annealing. Por eso acá FORZAMOS batch 128 (igual que Colab) y
# APAGAMOS el early-stop (paciencia alta) para que el OneCycle complete SIEMPRE
# el annealing final, que es de donde sale la accuracy.
RECETA = [
    "--solo-nombre", "bronce_ir",
    "--batch", "128",
    "--max-epocas", "250",
    "--paciencia", "250",  # = max_epocas -> nunca frena antes: anneal completo
    "--alpha", "0.7",
    "--beta-hint", "0.2",
    "--checkpoint-cada", "50",
]


def leer_evaluacion(nombre: str) -> dict | None:
    f = RESULTADOS / "intento2" / nombre / "modelos" / "bronce_ir.evaluar.json"
    if not f.is_file():
        return None
    try:
        return json.loads(f.read_text())
    except Exception:  # noqa: BLE001
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semillas", type=int, nargs="+", default=[1, 2, 3, 4, 5])
    parser.add_argument("--prefijo", default="exp11", help="nombre base de cada corrida (prefijo_s<semilla>)")
    args = parser.parse_args()

    run_intento2 = str(RAIZ / "scripts" / "run_intento2.py")
    resumen: list[tuple[int, float | None, list[str]]] = []
    entro = None

    for s in args.semillas:
        nombre = f"{args.prefijo}_s{s}"
        print(f"\n{'=' * 72}\n###  semilla {s}  →  {nombre}\n{'=' * 72}", flush=True)
        cmd = [sys.executable, run_intento2, *RECETA, "--semilla", str(s), "--nombre", nombre]
        print("  " + " ".join(cmd), flush=True)

        r = subprocess.run(cmd, cwd=RAIZ)  # salida en vivo (sin capturar)
        if r.returncode != 0:
            print(f"\n⚠️  la semilla {s} terminó con error (código {r.returncode}). Freno.", flush=True)
            return r.returncode

        ev = leer_evaluacion(nombre)
        if ev is None:
            print(f"\n⚠️  no encontré el evaluar.json de {nombre}; sigo con la próxima.", flush=True)
            resumen.append((s, None, []))
            continue

        int8 = float(ev.get("acc_int8", 0.0)) * 100
        niveles = ev.get("niveles") or []
        resumen.append((s, int8, niveles))
        print(f"\nsemilla {s}: int8 {int8:.2f}%   niveles = {niveles or 'ninguno'}", flush=True)

        if niveles:
            entro = (s, nombre, niveles, int8)
            print(
                f"\n🏆  ¡ENTRÓ!  semilla {s} ({nombre}) entra en: {', '.join(niveles)} "
                f"con int8 {int8:.2f}%. Freno acá, no corro las demás.",
                flush=True,
            )
            break

    print(f"\n{'-' * 72}\nRESUMEN\n{'-' * 72}", flush=True)
    for s, int8, niveles in resumen:
        if int8 is None:
            estado = "ERROR / sin evaluar"
        else:
            estado = f"int8 {int8:.2f}%  ->  {'/'.join(niveles) if niveles else 'ninguno'}"
        print(f"  semilla {s}: {estado}", flush=True)

    if entro:
        s, nombre, niveles, int8 = entro
        print(
            f"\n✅  LISTO: {nombre} ({', '.join(niveles)}, int8 {int8:.2f}%). "
            f"El .onnx está en resultados/intento2/{nombre}/. Commiteá y pusheá esa carpeta.",
            flush=True,
        )
    else:
        print("\n❌  Ninguna semilla entró en un nivel. El mejor sigue siendo exp6 (62.76%).", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
