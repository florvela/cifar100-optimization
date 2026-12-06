"""Chequeo ESTÁTICO (sin entrenar) de variantes de arquitectura para Bronce.

Mide params / pesos estimados / MACs / pico de cada cfg exportando el onnx y
corriendo `curso/evaluar.py --rapido`. NO entrena ni cuantiza. Sirve para elegir,
dentro del presupuesto de Bronce (pesos<=160KB, pico<=32KB, MACs<=30M), una
arquitectura que use el MARGEN de MACs/pico (hoy 1.92M/20KB) para ganar accuracy
sin subir los pesos (los strides no cambian la cantidad de parámetros).

    .venv/bin/python scripts/chequeo_arqui.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import torch  # noqa: E402

from curso.modelos import construir, exportar_onnx  # noqa: E402

EVALUAR = RAIZ / "curso" / "evaluar.py"
BRONCE = {"pesos": 163840, "pico": 32768, "macs": 30_000_000, "acc": 0.63}
PLATA = {"pesos": 131072, "pico": 24576, "macs": 8_000_000, "acc": 0.62}
ORO = {"pesos": 65536, "pico": 16384, "macs": 2_000_000, "acc": 0.52}
OBJETIVO = ORO  # presupuesto contra el que se chequea

# Variantes. La base (V0) es exp6. Las demás solo RELAJAN strides en etapas
# tardías para mantener mapas más grandes (más resolución = más accuracy) sin
# tocar canales/bloques → mismos params → mismos pesos.
VARIANTES = {
    # --- Oro: plata_r4 achicado ~a la mitad (misma resolución 8x8/4x4, canales chicos).
    # Presupuesto durísimo: MACs<=2M y pico<=16KB son lo que aprieta.
    # OA: 16/32/48, stage1 e2 (baja pico a 16x16), stage2@8x8 e2, termina en 4x4.
    "OA_16_32_48": {"stem": (16, 2), "stages": [
        ("ir", 16, 2, 2, 2), ("ir", 32, 2, 1, 2), ("ir", 48, 2, 2, 3)]},
    # OB: más chico aún.
    "OB_14_28_44": {"stem": (14, 2), "stages": [
        ("ir", 16, 2, 2, 2), ("ir", 28, 2, 1, 2), ("ir", 44, 2, 2, 2)]},
    # OC: termina en 2x2 (menos MACs/pico), por si OA/OB se pasan.
    "OC_16_32_48_end2": {"stem": (16, 2), "stages": [
        ("ir", 16, 2, 2, 2), ("ir", 32, 2, 2, 2), ("ir", 48, 2, 2, 3)]},
    # OD: depthwise-separable (sin expansión → pico bajo), termina en 4x4.
    "OD_dws_24_40_56": {"stem": (16, 2), "stages": [
        ("dws", 24, 2, 2, 1), ("dws", 40, 2, 1, 1), ("dws", 56, 2, 2, 1)]},
    # OE: un poco más grande, a ver cuánto margen de capacidad hay bajo Oro.
    "OE_18_36_52": {"stem": (16, 2), "stages": [
        ("ir", 18, 2, 2, 2), ("ir", 36, 2, 1, 2), ("ir", 52, 2, 2, 2)]},
}


def params(m) -> int:
    return sum(p.numel() for p in m.parameters())


def rapido(cfg, exacto=False) -> dict:
    """exacto=False: solo MACs/pico (--rapido, segundos). exacto=True: cuantiza el
    modelo SIN entrenar para medir el tamaño real del .espdl (pesos), que solo
    depende de la arquitectura. Usa --n-test 1 --sin-float para que sea rápido."""
    m = construir(cfg)
    n = params(m)
    with tempfile.TemporaryDirectory(dir=RAIZ) as d:
        onnx = Path(d) / "cand.onnx"
        js = Path(d) / "r.json"
        exportar_onnx(m, onnx)
        cmd = [sys.executable, str(EVALUAR), str(onnx), "--json", str(js)]
        cmd += ["--n-test", "1", "--sin-float"] if exacto else ["--rapido"]
        r = subprocess.run(cmd, cwd=RAIZ, capture_output=True, text=True)
        if not js.is_file():
            return {"params": n, "error": (r.stderr or r.stdout)[-800:]}
        d = json.loads(js.read_text())
    return {"params": n, "macs": d.get("macs"), "pico": d.get("pico_activaciones_bytes"),
            "pico_en": d.get("pico_en"), "pesos": d.get("pesos_bytes")}


def kb(b):
    return f"{b/1024:.1f}KB" if isinstance(b, int) else "?"


def main() -> int:
    o = OBJETIVO
    print(f"Presupuesto: pesos<={o['pesos']/1024:.0f}KB, pico<={o['pico']/1024:.0f}KB, "
          f"MACs<={o['macs']/1e6:.0f}M, acc>={o['acc']}\n")
    exacto = "--pesos" in sys.argv  # mide pesos reales cuantizando (más lento)
    print(f"{'variante':<26} {'params':>8} {'pesos':>9} {'pico':>9} {'MACs':>9}  cabe?")
    for nombre, cfg in VARIANTES.items():
        r = rapido(cfg, exacto=exacto)
        if "error" in r:
            print(f"{nombre:<26} {r['params']:>8}  ERROR: {r['error']}")
            continue
        pesos = r["pesos"] if exacto and r.get("pesos") else r["params"] + 33 * 1024
        cabe = (pesos <= o["pesos"] and r["pico"] <= o["pico"] and r["macs"] <= o["macs"])
        marca = "" if exacto else "~"
        print(f"{nombre:<26} {r['params']:>8} {marca+kb(pesos):>9} {kb(r['pico']):>9} "
              f"{r['macs']/1e6:>7.2f}M  {'SÍ' if cabe else 'NO'}   pico@{r.get('pico_en','')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
