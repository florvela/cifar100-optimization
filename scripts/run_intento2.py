"""Corre el intento 2 (arquitecturas dirigidas a entrar en un nivel).

    .venv/bin/python scripts/run_intento2.py
    .venv/bin/python scripts/run_intento2.py --reanudar
    .venv/bin/python scripts/run_intento2.py --solo-nivel bronce

No toca la búsqueda original: entrena los candidatos de `intento2/arquitecturas.py`
y escribe en `resultados/intento2/<timestamp>/`. El device de entrenamiento es
`auto` (CUDA/MPS/CPU); la evaluación oficial es en CPU.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from busqueda.dispositivo import batch_para, resolver  # noqa: E402
from busqueda.tabla import imprimir_tabla  # noqa: E402
from cifar100_opt.rutas import CACHE, CURSO, RESULTADOS  # noqa: E402
from intento2.correr import correr, iniciar_corrida, ultima_corrida  # noqa: E402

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
    parser.add_argument("--nombre", default=None,
                        help="nombre fijo de la corrida (p. ej. exp3); evita retomar otra por error")
    parser.add_argument("--solo-nivel", choices=["bronce", "plata", "oro"], default=None)
    parser.add_argument("--eval-device", default="cpu", help="device de evaluar.py (oficial: cpu)")
    parser.add_argument("--max-epocas", type=int, default=None,
                        help="override de épocas (estira el OneCycle; la paciencia igual frena solo)")
    parser.add_argument("--paciencia", type=int, default=None,
                        help="override de paciencia del early-stop (épocas sin mejorar la val)")
    parser.add_argument("--checkpoint-cada", type=int, default=0,
                        help="guardar checkpoint resumible cada N épocas y subirlo (0 = off)")
    parser.add_argument("--solo-nombre", default=None, help="entrenar solo el candidato con este nombre")
    parser.add_argument("--lr", type=float, default=None, help="override del LR (fine-tune: usar bajo, ej. 0.01)")
    parser.add_argument("--desde", default=None,
                        help="ruta a un .pth para warm-start (cargar esos pesos antes de entrenar)")
    parser.add_argument("--alpha", type=float, default=None,
                        help="override del peso de la KD por logits (más alto = más destilación)")
    parser.add_argument("--beta-hint", type=float, default=None,
                        help="override del peso de la KD por features (FitNets)")
    parser.add_argument("--temperatura", type=float, default=None, help="override de la temperatura de la KD")
    parser.add_argument("--qat", action="store_true",
                        help="entrenar quantization-aware (envuelve convs con fake-quant int8)")
    parser.add_argument("--relu6", action="store_true",
                        help="acotar activaciones: reemplaza nn.ReLU por nn.ReLU6 (clip en 6)")
    parser.add_argument("--semilla", type=int, default=None,
                        help="semilla del entrenamiento (para correr varias semillas)")
    args = parser.parse_args()

    device = resolver(args.device)
    batch = args.batch or batch_para(device)
    print(f"device={device}  batch={batch}  eval={args.eval_device}", flush=True)

    nombrada = (RESULTADOS / "intento2" / args.nombre) if args.nombre else None
    if nombrada is not None and (nombrada / "modelos").is_dir():
        # Corrida con nombre fijo ya existente: la retomo (idempotente/resumible).
        carpeta = nombrada
        print(f"Retomo corrida nombrada {carpeta}", flush=True)
    elif args.reanudar and args.nombre is None and ultima_corrida() is not None:
        carpeta = ultima_corrida()
        print(f"Reanudo {carpeta}", flush=True)
    else:
        carpeta = iniciar_corrida(args.nombre)
        print(f"Corrida nueva en {carpeta}", flush=True)

    # Enlace al dataset para evaluar.py (igual que la búsqueda original).
    datasets = CURSO / "datasets"
    datasets.mkdir(exist_ok=True)
    npz = CACHE / "cifar100.npz"
    destino = datasets / "cifar100.npz"
    if npz.is_file() and not destino.exists():
        destino.symlink_to(npz)

    def al_pesos(reg: dict) -> None:
        subir(carpeta, f"intento2 pesos: {reg['nombre']}.")

    def al_medido(reg: dict) -> None:
        subir(carpeta, f"intento2 medido: {reg['nombre']}.")

    def al_checkpoint(info: dict) -> None:
        subir(carpeta, f"intento2 checkpoint: {info['nombre']} ep{info['epoca']}.")

    correr(
        carpeta, device, batch,
        device_eval=args.eval_device,
        solo_nivel=args.solo_nivel,
        al_pesos=al_pesos, al_medido=al_medido,
        max_epocas=args.max_epocas, paciencia=args.paciencia,
        checkpoint_cada=args.checkpoint_cada, al_checkpoint=al_checkpoint,
        solo_nombre=args.solo_nombre, lr=args.lr, init_desde=args.desde,
        alpha=args.alpha, beta_hint=args.beta_hint, temperatura=args.temperatura,
        qat=args.qat, relu6=args.relu6, semilla=args.semilla,
    )

    print("\nTabla", flush=True)
    imprimir_tabla(carpeta)
    subir(carpeta, "intento2 completo, con tabla.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
