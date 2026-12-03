"""Cuarta tanda: un modelo por nivel.

No toca las tandas anteriores. Escribe en `resultados/tanda4/`.
Son tres modelos: bronce, plata y oro, cada uno con sus épocas.

    .venv/bin/python scripts/run_tanda4.py
    .venv/bin/python scripts/run_tanda4.py --solo bronce

Orden: bronce, plata, oro. Si un modelo ya está medido en esta
carpeta, no se vuelve a entrenar.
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

from cifar100_opt.rutas import RESULTADOS  # noqa: E402
from optimizaciones import tanda4_bronce, tanda4_oro, tanda4_plata  # noqa: E402
from optimizaciones.comun import parser_comun, preparar_opciones, texto, usar_corrida  # noqa: E402

PRUEBAS = [
    ("bronce", tanda4_bronce.ejecutar),
    ("plata", tanda4_plata.ejecutar),
    ("oro", tanda4_oro.ejecutar),
]
BASE = RESULTADOS / "tanda4"
REMOTO = "https://github.com/florvela/cifar100-optimization.git"


def carpetas_de_epocas(epocas: int) -> list[Path]:
    if not BASE.is_dir():
        return []
    marca = "_epocas-propias" if epocas <= 0 else f"_epocas-{epocas}"
    encontradas = []
    for carpeta in BASE.iterdir():
        if not carpeta.is_dir():
            continue
        indice = carpeta.name.find(marca)
        if indice < 0:
            continue
        despues = carpeta.name[indice + len(marca):]
        if despues and despues[0] not in "-_":
            continue
        encontradas.append(carpeta)
    return sorted(encontradas)


def prueba_lista(carpeta: Path, nombre: str) -> bool:
    ruta = carpeta / f"{nombre}.json"
    if not ruta.is_file() or not (carpeta / f"{nombre}.pth").is_file() or not (carpeta / f"{nombre}.onnx").is_file():
        return False
    try:
        datos = json.loads(ruta.read_text())
    except json.JSONDecodeError:
        return False
    return datos.get("nombre") == nombre and not datos.get("error") and isinstance(datos.get("accuracy_val"), (int, float))


def donde_esta(epocas: int, nombre: str) -> Path | None:
    for carpeta in reversed(carpetas_de_epocas(epocas)):
        if prueba_lista(carpeta, nombre):
            return carpeta
    return None


def carpeta_para_reanudar(epocas: int, solo: str | None, nombres: list[str]) -> Path | None:
    candidatas = []
    for carpeta in carpetas_de_epocas(epocas):
        resto = carpeta.name.split(f"_epocas-{epocas}", 1)[1]
        if solo and resto not in ("", f"_{solo}") and not resto.startswith(("-", f"_{solo}-")):
            continue
        if solo is None and resto and not resto.startswith("-"):
            continue
        candidatas.append(carpeta)
    if not candidatas:
        return None
    return max(candidatas, key=lambda carpeta: (sum(prueba_lista(carpeta, nombre) for nombre in nombres), carpeta.name))


def iniciar_tanda(epocas: int, solo: str | None) -> Path:
    from datetime import datetime
    momento = datetime.now().strftime("%Y%m%d-%H%M%S")
    marca = "propias" if epocas <= 0 else str(epocas)
    nombre = f"{momento}_epocas-{marca}"
    if solo:
        nombre += f"_{solo}"
    BASE.mkdir(parents=True, exist_ok=True)
    carpeta = BASE / nombre
    repetida = 2
    while carpeta.exists():
        carpeta = BASE / f"{nombre}-{repetida}"
        repetida += 1
    carpeta.mkdir()
    return usar_corrida(carpeta, epocas, solo)


def anotar(registro: dict) -> None:
    ruta = BASE / "indice.jsonl"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("a", encoding="utf-8") as archivo:
        archivo.write(json.dumps(registro, ensure_ascii=False) + "\n")


def subir_progreso(carpeta: Path, mensaje: str) -> None:
    token = os.environ.get("GITHUB_TOKEN", "").strip()
    if not token:
        return
    rutas = ["resultados/tanda4/indice.jsonl", str(carpeta.relative_to(RAIZ))]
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
            print("  No se creó un commit. La tanda sigue.", flush=True)
            return
        push = subprocess.run(
            ["git", "push", f"https://x-access-token:{token}@{REMOTO.removeprefix('https://')}", "HEAD:main"],
            cwd=RAIZ, capture_output=True, text=True, env=env,
        )
        print(push.stderr.replace(token, "***"))
        if push.returncode == 0:
            print(f"  Push listo: {mensaje}", flush=True)
        else:
            print("  El push falló. La tanda sigue.", flush=True)
    except Exception as exc:  # noqa: BLE001 — un fallo de git no tiene que cortar el entrenamiento
        print(f"  No pude subir ({type(exc).__name__}: {exc}). La tanda sigue.", flush=True)


def main() -> int:
    parser = parser_comun(__doc__)
    parser.set_defaults(epocas=0)
    parser.add_argument("--solo", choices=[nombre for nombre, _ in PRUEBAS], help="correr una sola prueba")
    args = parser.parse_args()
    elegidas = [(n, fn) for n, fn in PRUEBAS if args.solo in (None, n)]
    hechas = {nombre: donde_esta(args.epocas, nombre) for nombre, _ in elegidas}
    pendientes = [(n, fn) for n, fn in elegidas if hechas[n] is None]
    for nombre, _ in elegidas:
        if hechas[nombre] is not None:
            print(f"{nombre}: ya medida con {args.epocas} épocas en {hechas[nombre].name}. La salto.", flush=True)
    if not pendientes:
        print("Los tres modelos de esta tanda ya están medidos.", flush=True)
        return 0
    existente = carpeta_para_reanudar(args.epocas, args.solo, [nombre for nombre, _ in elegidas])
    if existente is not None and any(hechas.values()):
        carpeta = usar_corrida(existente, args.epocas, args.solo)
        print(f"Sigo en {carpeta}", flush=True)
    else:
        carpeta = iniciar_tanda(args.epocas, args.solo)
        print(f"Esta tanda se guarda en {carpeta}", flush=True)
        print("No escribe en resultados/optimizaciones, tanda2 ni tanda3.", flush=True)
    opciones = preparar_opciones(args)
    if args.epocas > 0:
        print(f"Épocas forzadas: {args.epocas}   batch: {opciones['batch']}   device: {opciones['device']}", flush=True)
    else:
        print(f"Épocas de cada modelo. Batch: {opciones['batch']}   device: {opciones['device']}", flush=True)
    print("Faltan: " + ", ".join(nombre for nombre, _ in pendientes), flush=True)
    anotar({
        "estado": "reanudada" if any(hechas.values()) else "empezada",
        "cuando": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "epocas": args.epocas,
        "batch": opciones["batch"],
        "device": opciones["device"],
        "solo": args.solo,
        "carpeta": str(carpeta),
        "saltadas": [nombre for nombre, origen in hechas.items() if origen is not None],
    })

    ruta = carpeta / "resumen.json"
    resultados = []
    fallos = 0
    for nombre, ejecutar in elegidas:
        if hechas[nombre] is not None:
            resultados.append(json.loads((hechas[nombre] / f"{nombre}.json").read_text()))
            continue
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
        anotar({
            "estado": "modelo_listo",
            "cuando": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "nombre": resultado.get("nombre", nombre),
            "epocas": args.epocas,
            "carpeta": str(carpeta),
            "accuracy_val": resultado.get("accuracy_val"),
            "segundos": resultado["segundos"],
            "error": resultado.get("error"),
        })
        subir_progreso(carpeta, f"Tanda 4, {resultado.get('nombre', nombre)}, {args.epocas} épocas.")

    print("\nResumen", flush=True)
    for resultado in resultados:
        print(" ", texto(resultado), flush=True)
    anotar({
        "estado": "terminada",
        "cuando": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "epocas": args.epocas,
        "solo": args.solo,
        "carpeta": str(carpeta),
        "fallos": fallos,
    })
    print(f"\nGuardado en {ruta}", flush=True)
    subir_progreso(carpeta, f"Tanda 4 completa, {args.epocas} épocas.")
    return 1 if fallos else 0


if __name__ == "__main__":
    sys.exit(main())
