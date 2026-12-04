"""Corre las dos tandas de la búsqueda y guarda todo.

    .venv/bin/python scripts/run_busqueda.py
    .venv/bin/python scripts/run_busqueda.py --solo-tanda 1
    .venv/bin/python scripts/run_busqueda.py --reanudar
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

# Colab inyecta matplotlib_inline; el venv 3.11 no lo acepta.
os.environ["MPLBACKEND"] = "Agg"

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from busqueda.dispositivo import batch_para, resolver  # noqa: E402
from busqueda.guardar import iniciar_corrida, ultima_corrida  # noqa: E402
from busqueda.tabla import imprimir_tabla  # noqa: E402
from busqueda.tanda1 import correr as correr_tanda1  # noqa: E402
from busqueda.tanda2 import correr as correr_tanda2  # noqa: E402
from busqueda.visual import figura_niveles  # noqa: E402

REMOTO = "https://github.com/florvela/cifar100-optimization.git"


def subir(carpeta: Path, mensaje: str) -> None:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        return
    rutas = [str(carpeta.relative_to(RAIZ))]
    env = os.environ.copy()
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        subprocess.run(["git", "add", "--", *rutas], cwd=RAIZ, check=True)
        commit = subprocess.run(
            [
                "git", "-c", "user.email=colab@users.noreply.github.com", "-c", "user.name=colab",
                "commit", "-m", mensaje, "--", *rutas,
            ],
            cwd=RAIZ, capture_output=True, text=True,
        )
        if commit.returncode != 0:
            print(commit.stdout)
            print(commit.stderr)
            return
        push = subprocess.run(
            ["git", "push", f"https://x-access-token:{token}@{REMOTO.removeprefix('https://')}", "HEAD:main"],
            cwd=RAIZ, capture_output=True, text=True, env=env,
        )
        print(push.stderr.replace(token, "***"))
    except Exception as exc:  # noqa: BLE001
        print(f"  no pude subir ({exc})", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=0)
    parser.add_argument("--reanudar", action="store_true", help="seguir la última corrida")
    parser.add_argument("--solo-tanda", type=int, choices=[1, 2], default=0)
    parser.add_argument("--eval-device", default="cpu", help="device de evaluar.py (oficial: cpu)")
    args = parser.parse_args()

    device = resolver(args.device)
    batch = args.batch or batch_para(device)
    print(f"device={device}  batch={batch}  eval={args.eval_device}", flush=True)

    if args.reanudar and ultima_corrida() is not None:
        carpeta = ultima_corrida()
        print(f"Reanudo {carpeta}", flush=True)
    else:
        carpeta = iniciar_corrida()
        print(f"Corrida nueva en {carpeta}", flush=True)

    # Enlace al dataset para evaluar.py
    datasets = RAIZ / "curso" / "datasets"
    datasets.mkdir(exist_ok=True)
    npz = RAIZ / ".cache" / "cifar100" / "cifar100.npz"
    destino = datasets / "cifar100.npz"
    if npz.is_file() and not destino.exists():
        destino.symlink_to(npz)

    def _etiqueta(reg: dict) -> str:
        origen = reg.get("origen") or ""
        return f"{reg['tanda']}/{origen + '/' if origen else ''}{reg['nombre']}"

    def al_pesos(reg: dict) -> None:
        # Push inmediato post-entrenamiento: el cómputo no depende de evaluar.py.
        subir(carpeta, f"Pesos: {_etiqueta(reg)}.")

    def al_medido(reg: dict) -> None:
        subir(carpeta, f"Medido: {_etiqueta(reg)}.")

    if args.solo_tanda in (0, 1):
        correr_tanda1(
            carpeta, device, batch, device_eval=args.eval_device,
            al_pesos=al_pesos, al_medido=al_medido,
        )
    if args.solo_tanda in (0, 2):
        correr_tanda2(
            carpeta, device, batch, device_eval=args.eval_device,
            al_pesos=al_pesos, al_medido=al_medido,
        )

    print("\nTabla", flush=True)
    imprimir_tabla(carpeta)
    figura = figura_niveles(carpeta)
    if figura:
        print(f"Imágenes: {figura}", flush=True)
    else:
        print("Ningún modelo entró en un nivel; no hay imágenes.", flush=True)
    subir(carpeta, "Búsqueda completa, con tabla.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
