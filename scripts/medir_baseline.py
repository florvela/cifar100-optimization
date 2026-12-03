"""Mide el baseline ResNet-56 sin optimizarlo.

Uso, desde cifar100-optimization:

    .venv/bin/python scripts/medir_baseline.py
    .venv/bin/python scripts/medir_baseline.py --sin-accuracy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import torch  # noqa: E402

from cifar100_opt.accuracy import accuracy_val  # noqa: E402
from cifar100_opt.estaticas import metricas_oficiales  # noqa: E402
from cifar100_opt.latencia import medir_latencia  # noqa: E402
from cifar100_opt.modelo import cargar_baseline  # noqa: E402
from cifar100_opt.perfil import perfilar  # noqa: E402
from cifar100_opt.reporte import armar, guardar, texto_reporte  # noqa: E402
from cifar100_opt.rutas import RESULTADOS  # noqa: E402
from cifar100_opt.tamano import medir_tamano  # noqa: E402


def parsear() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeticiones", type=int, default=100, help="inferencias cronometradas")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--batch-latencia", type=int, default=1)
    parser.add_argument("--batch-accuracy", type=int, default=128)
    parser.add_argument("--n-val", type=int, default=None, help="usar solo las primeras N imágenes de val")
    parser.add_argument("--device", default="cpu", help="dispositivo para la accuracy")
    parser.add_argument("--sin-accuracy", action="store_true")
    parser.add_argument("--sin-mps", action="store_true")
    parser.add_argument("--salida", type=Path, default=RESULTADOS / "baseline_local.json")
    return parser.parse_args()


def main() -> int:
    args = parsear()
    torch.manual_seed(0)

    print("1/4  cargando ResNet-56", flush=True)
    modelo, cfg = cargar_baseline()
    tamano = medir_tamano(modelo)
    perfil = perfilar(modelo)
    print(f"     {perfil['parametros']:,} parámetros, {perfil['macs'] / 1e6:.2f} M MACs", flush=True)

    print("2/4  métricas estáticas del ONNX (evaluar.py)", flush=True)
    oficial = metricas_oficiales()
    if oficial.get("disponible"):
        print(
            f"     pico {oficial['pico_activaciones_bytes'] / 1024:.1f} KB en {oficial['pico_en']}",
            flush=True,
        )
    else:
        print(f"     no disponible: {oficial.get('motivo')}", flush=True)

    print("3/4  latencia", flush=True)
    latencias = [medir_latencia(
        modelo,
        device="cpu",
        batch=args.batch_latencia,
        warmup=args.warmup,
        repeticiones=args.repeticiones,
    )]
    print(f"     CPU {latencias[0]['ms_por_imagen']:.2f} ms/imagen", flush=True)
    if not args.sin_mps and torch.backends.mps.is_available():
        try:
            latencias.append(medir_latencia(
                modelo,
                device="mps",
                batch=args.batch_latencia,
                warmup=args.warmup,
                repeticiones=args.repeticiones,
            ))
            print(f"     MPS {latencias[-1]['ms_por_imagen']:.2f} ms/imagen", flush=True)
        except Exception as exc:  # noqa: BLE001 — la latencia de CPU ya quedó medida
            print(f"     MPS no se pudo medir: {type(exc).__name__}: {exc}", flush=True)

    accuracy = None
    if not args.sin_accuracy:
        print("4/4  accuracy en validación", flush=True)
        try:
            accuracy = accuracy_val(modelo, n=args.n_val, batch=args.batch_accuracy, device=args.device)
            print(f"     top-1 val {100 * accuracy['top1']:.2f} %", flush=True)
        except Exception as exc:  # noqa: BLE001 — igual guardamos el resto de la medición
            accuracy = {"error": f"{type(exc).__name__}: {exc}"}
            print(f"     falló: {accuracy['error']}", flush=True)
    else:
        print("4/4  accuracy omitida", flush=True)

    reporte = armar(cfg, tamano, perfil, oficial, latencias, accuracy)
    ruta = guardar(reporte, args.salida)
    print()
    print(texto_reporte(reporte))
    print()
    print(f"Guardado en {ruta}")
    print(f"y en {ruta.with_suffix('.txt')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
