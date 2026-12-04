"""Segunda tanda: se apila sobre los modelos guardados de la primera."""

from __future__ import annotations

import copy
from collections.abc import Callable
from pathlib import Path

import torch
import torch.nn as nn

from busqueda.cuantizacion import desempaquetar_qat, envolver_qat, proyectar_int8
from busqueda.destilacion import canales_finales, hint_student_fn, hint_teacher_fn, proyector
from busqueda.entrenar import entrenar
from busqueda.guardar import guardar_experimento, listar_tanda1, medir_experimento, tiene_pesos, ya_medido
from busqueda.optimizacion import ALGORITMOS_SIN_CAMBIO_DE_GRAFO
from busqueda.poda import poda_no_estructurada
from cifar100_opt.modelo import cargar_baseline
from cifar100_opt.rutas import asegurar_tp_en_path


def _cargar_modelo_tanda1(registro: dict) -> nn.Module:
    asegurar_tp_en_path()
    from modelos import construir, resnet_cifar

    ckpt = torch.load(registro["pth"], map_location="cpu", weights_only=False)
    detalle = registro.get("detalle") or {}
    if "cfg" in detalle:
        modelo = construir(detalle["cfg"])
    elif "anchos" in detalle:
        modelo = construir(resnet_cifar(9, tuple(detalle["anchos"])))
    else:
        modelo, _ = cargar_baseline()
        for p in modelo.parameters():
            p.requires_grad_(True)
        try:
            modelo.load_state_dict(ckpt["state_dict"], strict=True)
            return modelo.eval()
        except RuntimeError:
            from busqueda.factorizacion import aplicar_svd_fc, aplicar_tucker
            from busqueda.optimizacion import plegar_bn
            if registro["nombre"] == "tucker":
                modelo, _ = aplicar_tucker(modelo)
            elif registro["nombre"] == "svd_fc":
                modelo, _ = aplicar_svd_fc(modelo)
            elif registro["nombre"] == "bn_folding":
                modelo, _ = plegar_bn(modelo)
            modelo.load_state_dict(ckpt["state_dict"], strict=False)
            return modelo.eval()
    modelo.load_state_dict(ckpt["state_dict"])
    return modelo.eval()


def correr(
    carpeta: Path,
    device: str,
    batch: int,
    device_eval: str = "cpu",
    al_pesos: Callable[[dict], None] | None = None,
    al_medido: Callable[[dict], None] | None = None,
) -> list[dict]:
    resultados = []
    padres = listar_tanda1(carpeta)
    if not padres:
        print("No hay modelos de tanda1 para apilar.", flush=True)
        return resultados

    def _cerrar_si_faltaba(nombre: str, origen: str, armar_y_entrenar) -> None:
        if ya_medido(carpeta, "tanda2", nombre, origen):
            print(f"  ya medido {nombre}/{origen}, lo salto", flush=True)
            return
        if tiene_pesos(carpeta, "tanda2", nombre, origen):
            print(f"  pesos de {nombre}/{origen} ya estaban; mido", flush=True)
            reg = medir_experimento(carpeta, "tanda2", nombre, origen, device_eval=device_eval)
            if al_medido is not None:
                al_medido(reg)
            resultados.append(reg)
            return
        modelo, tecnica, ent, extras, saltar, heredado = armar_y_entrenar()
        reg = guardar_experimento(
            carpeta, "tanda2", nombre, modelo, tecnica, origen, ent, device_eval,
            extras=extras, saltar_evaluar=saltar, heredado=heredado,
            al_pesos=al_pesos, al_medido=al_medido,
        )
        resultados.append(reg)

    for padre in padres:
        origen = padre["nombre"]
        print(f"\n=== tanda2 sobre {origen} ===", flush=True)
        base = _cargar_modelo_tanda1(padre)
        eval_padre = padre.get("evaluacion") or {}
        heredado = {
            **{k: eval_padre.get(k) for k in (
                "macs", "pico_activaciones_bytes", "pesos_bytes", "parametros",
                "acc_int8", "acc_float", "niveles", "compite", "score",
            )},
            "espdl_copiado": padre.get("espdl"),
        }

        def _logits():
            print(f"  destilacion_logits sobre {origen}", flush=True)
            alumno = copy.deepcopy(base)
            for p in alumno.parameters():
                p.requires_grad_(True)
            teacher, _ = cargar_baseline()
            ent = entrenar(alumno, device=device, batch=batch, lr=1e-2, teacher=teacher, alpha=0.5)
            return alumno, "destilación por logits", ent, None, False, None

        _cerrar_si_faltaba("destilacion_logits", origen, _logits)

        def _features():
            print(f"  destilacion_features sobre {origen}", flush=True)
            alumno = copy.deepcopy(base)
            for p in alumno.parameters():
                p.requires_grad_(True)
            teacher, _ = cargar_baseline()
            c_s = canales_finales(alumno)
            c_t = canales_finales(teacher)
            alumno.hint_proj = proyector(c_s, c_t)
            ent = entrenar(
                alumno, device=device, batch=batch, lr=1e-2, teacher=teacher, alpha=0.5,
                hint_student=hint_student_fn(alumno.hint_proj),
                hint_teacher=hint_teacher_fn(), beta_hint=0.1,
            )
            del alumno.hint_proj
            return alumno, "destilación por features", ent, None, False, None

        try:
            _cerrar_si_faltaba("destilacion_features", origen, _features)
        except Exception as exc:  # noqa: BLE001
            print(f"  destilacion_features falló: {exc}", flush=True)

        def _qat():
            print(f"  qat sobre {origen}", flush=True)
            alumno, info = envolver_qat(base)
            for p in alumno.parameters():
                p.requires_grad_(True)
            teacher, _ = cargar_baseline()
            ent = entrenar(alumno, device=device, batch=batch, lr=1e-3, teacher=teacher, alpha=0.5, paciencia=6)
            alumno = desempaquetar_qat(alumno)
            proyectar_int8(alumno)
            return alumno, "QAT + proyección int8", ent, {"detalle": info}, False, None

        _cerrar_si_faltaba("qat", origen, _qat)

        def _poda():
            print(f"  poda_no_estructurada sobre {origen}", flush=True)
            alumno, info = poda_no_estructurada(base)
            for p in alumno.parameters():
                p.requires_grad_(True)
            teacher, _ = cargar_baseline()
            ent = entrenar(alumno, device=device, batch=batch, lr=1e-2, teacher=teacher, alpha=0.5, paciencia=6)
            return alumno, "poda no estructurada sobre modelo achicado", ent, {"detalle": info}, False, None

        _cerrar_si_faltaba("poda_no_estructurada", origen, _poda)

        for algo in ALGORITMOS_SIN_CAMBIO_DE_GRAFO:
            def _algo(a=algo):
                print(f"  {a} sobre {origen} (sin cambio de grafo)", flush=True)
                alumno = copy.deepcopy(base)
                return (
                    alumno,
                    f"{a} (registro: evaluar.py no cambia el conteo)",
                    {"epocas": 0, "mejor_val": None, "historia": [], "nota": "sin reentrenar"},
                    None,
                    True,
                    heredado,
                )

            _cerrar_si_faltaba(algo, origen, _algo)

    return resultados
