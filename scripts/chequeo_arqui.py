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

# Variantes. La base (V0) es exp6. Las demás solo RELAJAN strides en etapas
# tardías para mantener mapas más grandes (más resolución = más accuracy) sin
# tocar canales/bloques → mismos params → mismos pesos.
VARIANTES = {
    # V0: exp6 tal cual. Termina en 2x2.
    "V0_exp6": {"stem": (20, 2), "stages": [
        ("ir", 28, 2, 2, 3), ("ir", 56, 2, 2, 3), ("ir", 88, 2, 2, 3)]},
    # V1: última etapa stride 1 → termina en 4x4.
    "V1_last_s1": {"stem": (20, 2), "stages": [
        ("ir", 28, 2, 2, 3), ("ir", 56, 2, 2, 3), ("ir", 88, 2, 1, 3)]},
    # V2: últimas dos etapas stride 1 → termina en 8x8 (topología tipo ResNet-CIFAR).
    "V2_last2_s1": {"stem": (20, 2), "stages": [
        ("ir", 28, 2, 2, 3), ("ir", 56, 2, 1, 3), ("ir", 88, 2, 1, 3)]},
    # V3: como V2 pero sumando 1 bloque por etapa tardía (más capacidad; sube params).
    "V3_last2_s1_mas_bloques": {"stem": (20, 2), "stages": [
        ("ir", 28, 2, 2, 3), ("ir", 56, 3, 1, 3), ("ir", 88, 3, 1, 3)]},
    # V4: stage2 a 8x8 pero stage3 vuelve a 4x4 (controla el pico, más cómputo a 8x8).
    "V4_st2_s1_st3_s2": {"stem": (20, 2), "stages": [
        ("ir", 28, 2, 2, 3), ("ir", 56, 2, 1, 3), ("ir", 88, 2, 2, 3)]},
    # V5: termina en 8x8 pero con expansión 2 en las etapas tardías (baja el pico).
    "V5_end8_exp2_late": {"stem": (20, 2), "stages": [
        ("ir", 28, 2, 2, 3), ("ir", 56, 2, 1, 2), ("ir", 88, 2, 1, 2)]},
    # V6: expansión 2 en todo, termina en 8x8.
    "V6_exp2_end8": {"stem": (20, 2), "stages": [
        ("ir", 28, 2, 2, 2), ("ir", 56, 2, 1, 2), ("ir", 88, 2, 1, 2)]},
    # V7: exp2, canales un poco más anchos (usa el margen de pesos), termina en 8x8.
    "V7_exp2_wide_end8": {"stem": (24, 2), "stages": [
        ("ir", 32, 2, 2, 2), ("ir", 64, 2, 1, 2), ("ir", 96, 2, 1, 2)]},
    # V8: exp2 end 8x8, más ancho aún para recuperar los ~125k params de exp6.
    "V8_exp2_wide8_end8": {"stem": (24, 2), "stages": [
        ("ir", 36, 2, 2, 2), ("ir", 72, 2, 1, 2), ("ir", 112, 2, 1, 2)]},
    # V9: como V8, el más ancho que todavía entre en pico<=32.
    "V9_exp2_wider_end8": {"stem": (28, 2), "stages": [
        ("ir", 40, 2, 2, 2), ("ir", 80, 2, 1, 2), ("ir", 120, 2, 1, 2)]},
    # V10: 125k params de exp6 pero stage2 Y stage3 con 1 bloque extra a 4x4/8x8 mixto.
    "V10_st2_s1_3b": {"stem": (20, 2), "stages": [
        ("ir", 28, 2, 2, 3), ("ir", 56, 3, 1, 3), ("ir", 88, 2, 2, 3)]},
}


def params(m) -> int:
    return sum(p.numel() for p in m.parameters())


def rapido(cfg) -> dict:
    m = construir(cfg)
    n = params(m)
    with tempfile.TemporaryDirectory(dir=RAIZ) as d:
        onnx = Path(d) / "cand.onnx"
        js = Path(d) / "r.json"
        exportar_onnx(m, onnx)
        r = subprocess.run(
            [sys.executable, str(EVALUAR), str(onnx), "--rapido", "--json", str(js)],
            cwd=RAIZ, capture_output=True, text=True,
        )
        if not js.is_file():
            return {"params": n, "error": (r.stderr or r.stdout)[-800:]}
        d = json.loads(js.read_text())
    return {"params": n, "macs": d.get("macs"), "pico": d.get("pico_activaciones_bytes"),
            "pico_en": d.get("pico_en")}


def kb(b):
    return f"{b/1024:.1f}KB" if isinstance(b, int) else "?"


def main() -> int:
    print(f"Presupuesto BRONCE: pesos<=160KB, pico<=32KB, MACs<=30M, acc>=0.63\n")
    print(f"{'variante':<26} {'params':>8} {'pesos~':>9} {'pico':>9} {'MACs':>9}  cabe?")
    for nombre, cfg in VARIANTES.items():
        r = rapido(cfg)
        if "error" in r:
            print(f"{nombre:<26} {r['params']:>8}  ERROR: {r['error']}")
            continue
        pesos_est = r["params"] + 33 * 1024  # overhead ~33KB (empírico de exp6)
        cabe = (pesos_est <= BRONCE["pesos"] and r["pico"] <= BRONCE["pico"]
                and r["macs"] <= BRONCE["macs"])
        print(f"{nombre:<26} {r['params']:>8} {kb(pesos_est):>9} {kb(r['pico']):>9} "
              f"{r['macs']/1e6:>7.2f}M  {'SÍ' if cabe else 'NO'}   pico@{r.get('pico_en','')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
