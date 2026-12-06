"""Corre el intento 2: entrena cada candidato con KD y lo mide con el evaluador
oficial. Escribe en `resultados/intento2/<timestamp>/` (carpeta separada de la
búsqueda original). Reutiliza toda la plomería de `busqueda/` en modo lectura.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import torch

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


def _a_relu6(modelo: torch.nn.Module) -> int:
    """Reemplaza cada `nn.ReLU` por `nn.ReLU6` (clip en 6) sobre el objeto modelo,
    sin tocar `curso/modelos.py`. ReLU6 no tiene parámetros → no cambia las claves
    del state_dict ni los caminos de los módulos (la KD por features sigue igual).
    Devuelve cuántas activaciones se acotaron."""
    nn = torch.nn
    cambiadas = 0

    def recorrer(modulo: torch.nn.Module) -> None:
        nonlocal cambiadas
        for nombre, hijo in list(modulo.named_children()):
            if isinstance(hijo, nn.ReLU):
                setattr(modulo, nombre, nn.ReLU6(inplace=getattr(hijo, "inplace", False)))
                cambiadas += 1
            else:
                recorrer(hijo)

    recorrer(modelo)
    return cambiadas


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
    solo_nombre: str | None = None,
    lr: float | None = None,
    init_desde: str | None = None,
    alpha: float | None = None,
    beta_hint: float | None = None,
    temperatura: float | None = None,
    qat: bool = False,
    relu6: bool = False,
    semilla: int | None = None,
) -> list[dict]:
    """`max_epocas`/`paciencia` son overrides opcionales de la receta de cada
    candidato (default None = usar lo que dice la receta). Sirven para el
    experimento 3 (entrenar más tiempo) sin cambiar `arquitecturas.py`.

    `checkpoint_cada` > 0 (experimento 4): entrena con `entrenar_largo`, que
    guarda un checkpoint resumible cada N épocas y lo sube con `al_checkpoint`.
    Si Colab se corta, al reanudar la corrida el candidato sigue desde ahí.

    Experimento 5 (fine-tune / warm-start): `solo_nombre` filtra a un candidato;
    `init_desde` carga los pesos de un `.pth` previo ANTES de entrenar (p. ej. el
    modelo de 62.31% de exp3); `lr` override baja el LR para pulir sin desarmarlo.

    Experimento 8 (QAT): `qat=True` envuelve las Conv2d con `ConvQAT` (fake-quant
    por STE sobre los pesos, `busqueda/cuantizacion.py`) ANTES de entrenar, así el
    modelo aprende pesos amigables a int8; al terminar se desempaquetan los
    wrappers y se proyectan los pesos a la grilla int8. Mismo patrón que la QAT de
    `busqueda/tanda2.py`. Ataca la caída de accuracy al cuantizar.

    Experimento 10 (ReLU6): `relu6=True` reemplaza las `nn.ReLU` del modelo por
    `nn.ReLU6` (clip en 6), sobre el objeto (no toca `curso/modelos.py`). Acota las
    activaciones → el PTQ del evaluador cuantiza más limpio (la pérdida int8 la
    dominan las activaciones, no los pesos). `semilla` fija la semilla del
    entrenamiento (default None = 0) para poder correr varias semillas."""
    resultados = []
    teacher, _ = cargar_baseline()
    c_teacher = canales_finales(teacher)

    pesos_init = None
    if init_desde is not None:
        ck = torch.load(init_desde, map_location="cpu", weights_only=False)
        pesos_init = ck["state_dict"] if isinstance(ck, dict) and "state_dict" in ck else ck
        print(f"  warm-start: cargo pesos de {init_desde}", flush=True)

    for cand in CANDIDATOS:
        if solo_nivel and cand["nivel"] != solo_nivel:
            continue
        nombre = cand["nombre"]
        if solo_nombre and nombre != solo_nombre:
            continue
        if ya_medido(carpeta, TANDA, nombre):
            print(f"  ya medido {nombre}, lo salto", flush=True)
            continue

        receta = cand["receta"]
        tecnica = f"[{cand['nivel']}/camino {cand['camino']}] {_resumen_cfg(cand['cfg'])}"
        print(f"\n=== intento2: {nombre}  ({tecnica}) ===", flush=True)

        modelo = _construir(cand["cfg"])
        if pesos_init is not None:
            modelo.load_state_dict(pesos_init)  # warm-start desde el .pth previo
        if relu6:
            n6 = _a_relu6(modelo)  # acota activaciones (ReLU6) para cuantizar más limpio
            print(f"  relu6: {n6} activaciones acotadas", flush=True)
        info_qat = None
        if qat:
            from busqueda.cuantizacion import envolver_qat

            modelo, info_qat = envolver_qat(modelo)  # fake-quant STE sobre las convs
            print(f"  qat: {info_qat}", flush=True)
        for p in modelo.parameters():
            p.requires_grad_(True)

        hint_s = hint_t = None
        if receta.get("use_features"):
            modelo.hint_proj = proyector(canales_finales(modelo), c_teacher)
            hint_s = hint_student_fn(modelo.hint_proj)
            hint_t = hint_teacher_fn()

        beta_base = receta.get("beta_hint", 0.0) if receta.get("use_features") else 0.0
        comunes = dict(
            device=device,
            batch=batch,
            semilla=semilla if semilla is not None else 0,
            lr=lr if lr is not None else receta["lr"],
            teacher=teacher,
            alpha=alpha if alpha is not None else receta["alpha"],
            temperatura=temperatura if temperatura is not None else receta.get("temperatura", 4.0),
            paciencia=paciencia if paciencia is not None else receta["paciencia"],
            max_epocas=max_epocas if max_epocas is not None else receta["max_epocas"],
            hint_student=hint_s,
            hint_teacher=hint_t,
            beta_hint=(beta_hint if beta_hint is not None else beta_base) if receta.get("use_features") else 0.0,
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

        if qat:
            from busqueda.cuantizacion import desempaquetar_qat, proyectar_int8

            modelo = desempaquetar_qat(modelo)  # saca wrappers, convs normales
            proyectar_int8(modelo)  # pesos a la grilla int8 (siguen float)

        detalle = {"cfg": cand["cfg"]}
        if info_qat is not None:
            detalle["qat"] = info_qat
        reg = guardar_experimento(
            carpeta, TANDA, nombre, modelo, tecnica,
            origen=None, entrenamiento=ent, device_eval=device_eval,
            extras={"detalle": detalle, "nivel_objetivo": cand["nivel"], "camino": cand["camino"]},
            al_pesos=al_pesos, al_medido=al_medido,
        )
        resultados.append(reg)

    return resultados
