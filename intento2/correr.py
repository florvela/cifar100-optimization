"""Corre el intento 2: entrena cada candidato con KD y lo mide con el evaluador
oficial. Escribe en `resultados/intento2/<timestamp>/` (carpeta separada de la
búsqueda original). Reutiliza toda la plomería de `busqueda/` en modo lectura.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

from busqueda.destilacion import canales_finales, hint_student_fn, hint_teacher_fn, proyector
from busqueda.entrenar import entrenar
from busqueda.guardar import guardar_experimento, rutas_experimento, ya_medido
from cifar100_opt.modelo import cargar_baseline
from cifar100_opt.rutas import RESULTADOS, asegurar_tp_en_path

from intento2.arquitecturas import CANDIDATOS

TANDA = "modelos"


def _resumen_cfg(cfg: dict) -> str:
    stem = cfg["stem"]
    etapas = " ".join(f"{t}{c}x{n}/s{s}/e{e}" for t, c, n, s, e in cfg["stages"])
    return f"stem{stem[0]}/s{stem[1]} | {etapas}"


def iniciar_corrida(nombre: str | None = None) -> Path:
    momento = datetime.now().strftime("%Y%m%d-%H%M%S")
    base = RESULTADOS / "intento2"
    carpeta = base / (nombre or momento)
    repetida = 2
    while carpeta.exists():
        carpeta = base / f"{(nombre or momento)}-{repetida}"
        repetida += 1
    (carpeta / TANDA).mkdir(parents=True)
    for nivel in ("bronce", "plata", "oro"):
        (carpeta / nivel).mkdir()
    return carpeta


def ultima_corrida() -> Path | None:
    base = RESULTADOS / "intento2"
    if not base.is_dir():
        return None
    candidatas = sorted(p for p in base.iterdir() if p.is_dir() and (p / TANDA).is_dir())
    return candidatas[-1] if candidatas else None


def _construir(cfg: dict):
    asegurar_tp_en_path()
    from modelos import construir

    return construir(cfg)


def correr(
    carpeta: Path,
    device: str,
    batch: int,
    device_eval: str = "cpu",
    solo_nivel: str | None = None,
    al_pesos: Callable[[dict], None] | None = None,
    al_medido: Callable[[dict], None] | None = None,
    max_epocas: int | None = None,
    paciencia: int | None = None,
    checkpoint_cada: int = 0,
    al_checkpoint: Callable[[dict], None] | None = None,
) -> list[dict]:
    """`max_epocas`/`paciencia` son overrides opcionales de la receta de cada
    candidato (default None = usar lo que dice la receta). Sirven para el
    experimento 3 (entrenar más tiempo) sin cambiar `arquitecturas.py`.

    `checkpoint_cada` > 0 (experimento 4): entrena con `entrenar_largo`, que
    guarda un checkpoint resumible cada N épocas y lo sube con `al_checkpoint`.
    Si Colab se corta, al reanudar la corrida el candidato sigue desde ahí."""
    resultados = []
    teacher, _ = cargar_baseline()
    c_teacher = canales_finales(teacher)

    for cand in CANDIDATOS:
        if solo_nivel and cand["nivel"] != solo_nivel:
            continue
        nombre = cand["nombre"]
        if ya_medido(carpeta, TANDA, nombre):
            print(f"  ya medido {nombre}, lo salto", flush=True)
            continue

        receta = cand["receta"]
        tecnica = f"[{cand['nivel']}/camino {cand['camino']}] {_resumen_cfg(cand['cfg'])}"
        print(f"\n=== intento2: {nombre}  ({tecnica}) ===", flush=True)

        modelo = _construir(cand["cfg"])
        for p in modelo.parameters():
            p.requires_grad_(True)

        hint_s = hint_t = None
        if receta.get("use_features"):
            modelo.hint_proj = proyector(canales_finales(modelo), c_teacher)
            hint_s = hint_student_fn(modelo.hint_proj)
            hint_t = hint_teacher_fn()

        comunes = dict(
            device=device,
            batch=batch,
            lr=receta["lr"],
            teacher=teacher,
            alpha=receta["alpha"],
            temperatura=receta.get("temperatura", 4.0),
            paciencia=paciencia if paciencia is not None else receta["paciencia"],
            max_epocas=max_epocas if max_epocas is not None else receta["max_epocas"],
            hint_student=hint_s,
            hint_teacher=hint_t,
            beta_hint=receta.get("beta_hint", 0.0) if receta.get("use_features") else 0.0,
        )
        if checkpoint_cada and checkpoint_cada > 0:
            from intento2.entrenar_largo import entrenar_largo

            destino = rutas_experimento(carpeta, TANDA, nombre)["destino"]
            ckpt = destino / f"{nombre}.ckpt.pth"
            ent = entrenar_largo(
                modelo, cada=checkpoint_cada, ckpt_path=ckpt,
                al_checkpoint=al_checkpoint, **comunes,
            )
        else:
            ent = entrenar(modelo, **comunes)

        if hasattr(modelo, "hint_proj"):
            del modelo.hint_proj

        reg = guardar_experimento(
            carpeta, TANDA, nombre, modelo, tecnica,
            origen=None, entrenamiento=ent, device_eval=device_eval,
            extras={"detalle": {"cfg": cand["cfg"]}, "nivel_objetivo": cand["nivel"], "camino": cand["camino"]},
            al_pesos=al_pesos, al_medido=al_medido,
        )
        resultados.append(reg)

    return resultados
