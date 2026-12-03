"""Corre las pruebas de compresión una detrás de la otra.

Uso, desde cifar100-optimization:

    .venv/bin/python scripts/run_optimizations.py
    .venv/bin/python scripts/run_optimizations.py --solo poda --epocas 5

El orden es fijo y lineal: cuantización, poda, factorización,
arquitectura chica y destilación. No hay nada en paralelo.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from optimizaciones import arquitectura, cuantizacion, destilacion, factorizacion, poda  # noqa: E402
from optimizaciones.comun import anotar_indice, iniciar_corrida, parser_comun, preparar_opciones, texto  # noqa: E402

PRUEBAS = [
    ("cuantizacion", cuantizacion.ejecutar),
    ("poda", poda.ejecutar),
    ("factorizacion", factorizacion.ejecutar),
    ("arquitectura", arquitectura.ejecutar),
    ("destilacion", destilacion.ejecutar),
]
REMOTO = "https://github.com/florvela/cifar100-optimization.git"


def _relativo(ruta: Path) -> str:
    try:
        return str(ruta.resolve().relative_to(RAIZ))
    except ValueError:
        return str(ruta)


def subir_progreso(carpeta: Path, mensaje: str) -> None:
    """Commit y push de esta corrida. Solo corre si el notebook dejó GITHUB_TOKEN."""
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        return
    rutas = ["resultados/optimizaciones/indice.jsonl", _relativo(carpeta)]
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
            print("  No se creó un commit. La corrida sigue.", flush=True)
            return
        push = subprocess.run(
            ["git", "push", f"https://x-access-token:{token}@{REMOTO.removeprefix('https://')}", "HEAD:main"],
            cwd=RAIZ, capture_output=True, text=True, env=env,
        )
        print(push.stderr.replace(token, "***"))
        if push.returncode == 0:
            print(f"  Push listo: {mensaje}", flush=True)
        else:
            print("  El push falló. La corrida sigue.", flush=True)
    except Exception as exc:  # noqa: BLE001 — un fallo de git no tiene que cortar el entrenamiento
        print(f"  No pude subir ({type(exc).__name__}: {exc}). La corrida sigue.", flush=True)


def main() -> int:
    parser = parser_comun(__doc__)
    parser.add_argument("--solo", choices=[nombre for nombre, _ in PRUEBAS], help="correr una sola prueba")
    args = parser.parse_args()
    elegidas = [(n, fn) for n, fn in PRUEBAS if args.solo in (None, n)]
    carpeta = iniciar_corrida(args.epocas, args.solo)
    opciones = preparar_opciones(args)
    print("Pruebas en serie, sin paralelismo.", flush=True)
    print(f"Épocas: {args.epocas}   batch: {opciones['batch']}   device: {opciones['device']}", flush=True)
    if opciones["device"] == "cpu":
        print("La cuantización no entrena. El resto sí: en CPU cada época tarda.", flush=True)
    else:
        print("La cuantización no entrena. El resto entrena en la GPU, una prueba por vez.", flush=True)
    print("Orden: " + ", ".join(nombre for nombre, _ in elegidas), flush=True)
    print(f"Esta corrida se guarda en {carpeta}", flush=True)
    print("No pisa carpetas de corridas anteriores.", flush=True)
    anotar_indice({
        "estado": "empezada",
        "cuando": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "epocas": args.epocas,
        "batch": opciones["batch"],
        "device": opciones["device"],
        "solo": args.solo,
        "carpeta": str(carpeta),
    })

    ruta = carpeta / "resumen.json"
    resultados = []
    fallos = 0
    for nombre, ejecutar in elegidas:
        inicio = time.perf_counter()
        try:
            resultado = ejecutar(opciones)
        except Exception as exc:  # noqa: BLE001 — una prueba no tiene que cortar las siguientes
            traceback.print_exc()
            resultado = {"nombre": nombre, "error": f"{type(exc).__name__}: {exc}"}
            fallos += 1
            print(texto(resultado), flush=True)
        resultado["segundos"] = round(time.perf_counter() - inicio, 1)
        resultados.append(resultado)
        ruta.write_text(json.dumps(resultados, indent=2, ensure_ascii=False) + "\n")
        anotar_indice({
            "estado": "modelo_listo",
            "cuando": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "nombre": resultado.get("nombre", nombre),
            "epocas": args.epocas,
            "carpeta": str(carpeta),
            "accuracy_val": resultado.get("accuracy_val"),
            "segundos": resultado["segundos"],
            "error": resultado.get("error"),
        })
        subir_progreso(carpeta, f"Resultados de {resultado.get('nombre', nombre)}, {args.epocas} épocas.")

    print("\nResumen", flush=True)
    for resultado in resultados:
        print(" ", texto(resultado), flush=True)
    anotar_indice({
        "estado": "terminada",
        "cuando": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "epocas": args.epocas,
        "solo": args.solo,
        "carpeta": str(carpeta),
        "fallos": fallos,
        "pruebas": [
            {
                "nombre": r.get("nombre"),
                "accuracy_val": r.get("accuracy_val"),
                "macs": r.get("macs"),
                "pico_activaciones_bytes": r.get("pico_activaciones_bytes"),
                "latencia_ms": r.get("latencia_ms"),
                "segundos": r.get("segundos"),
                "error": r.get("error"),
            }
            for r in resultados
        ],
    })
    print(f"\nGuardado en {ruta}", flush=True)
    subir_progreso(carpeta, f"Corrida completa, {args.epocas} épocas.")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
