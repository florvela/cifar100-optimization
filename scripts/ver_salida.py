"""Muestra la salida del baseline en imágenes de validación.

Uso, desde cifar100-optimization:

    .venv/bin/python scripts/ver_salida.py
    .venv/bin/python scripts/ver_salida.py --n 10
    .venv/bin/python scripts/ver_salida.py --desde 20 --completo
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

import torch  # noqa: E402

from cifar100_opt.clases import nombre_clase  # noqa: E402
from cifar100_opt.modelo import cargar_baseline  # noqa: E402
from cifar100_opt.rutas import CACHE, asegurar_tp_en_path  # noqa: E402


def parsear() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=5, help="cuántas imágenes de validación mostrar")
    parser.add_argument("--desde", type=int, default=0, help="índice de la primera imagen")
    parser.add_argument("--top", type=int, default=3, help="clases más probables a imprimir")
    parser.add_argument("--logits", type=int, default=8, help="cuántos logits crudos mostrar por imagen")
    parser.add_argument("--completo", action="store_true", help="imprimir los 100 logits")
    return parser.parse_args()


def main() -> int:
    args = parsear()
    if args.n < 1 or args.desde < 0:
        print("`--n` tiene que ser al menos 1 y `--desde` no puede ser negativo", file=sys.stderr)
        return 1

    asegurar_tp_en_path()
    from datos import cargar_splits, normalizar

    print("cargando ResNet-56", flush=True)
    modelo, _ = cargar_baseline()
    modelo.eval()

    imagenes, etiquetas = cargar_splits(CACHE)["val"]
    fin = min(args.desde + args.n, len(etiquetas))
    if args.desde >= len(etiquetas):
        print(f"la validación tiene {len(etiquetas)} imágenes; `--desde {args.desde}` se pasa", file=sys.stderr)
        return 1

    lote = imagenes[args.desde:fin]
    reales = etiquetas[args.desde:fin]
    with torch.inference_mode():
        logits = modelo(normalizar(lote))

    print(f"salida: {tuple(logits.shape)}  {logits.dtype}")
    print("una fila por imagen, 100 logits (uno por clase de CIFAR-100)")
    print()
    for i, fila in enumerate(logits):
        indice = args.desde + i
        probs = torch.softmax(fila, 0)
        valores, clases = torch.topk(probs, min(args.top, probs.numel()))
        crudos = fila.tolist() if args.completo else fila[:args.logits].tolist()
        print(f"[{indice}] real {nombre_clase(int(reales[i]))}")
        print("    logits =", [round(v, 2) for v in crudos])
        print("    top    =", ", ".join(
            f"{nombre_clase(int(clase))} {prob:.2f}" for prob, clase in zip(valores, clases)
        ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
