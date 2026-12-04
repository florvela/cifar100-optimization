"""Segunda tanda: se apila sobre los modelos guardados de la primera."""

from __future__ import annotations

import copy
from pathlib import Path

import torch
import torch.nn as nn

from busqueda.cuantizacion import desempaquetar_qat, envolver_qat, proyectar_int8
from busqueda.destilacion import canales_finales, hint_student_fn, hint_teacher_fn, proyector
from busqueda.entrenar import entrenar
from busqueda.guardar import guardar_experimento, listar_tanda1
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
        # tucker / svd / bn_folding: misma topología base, puede haber Sequential en lugar de Conv
        # cargamos baseline y state_dict; si falla por forma, reconstruimos desde onnx no aplica
        modelo, _ = cargar_baseline()
        for p in modelo.parameters():
            p.requires_grad_(True)
        # para tucker el grafo cambió: intentamos load estricto=False tras reconstruir con tucker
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


def correr(carpeta: Path, device: str, batch: int, device_eval: str = "cpu") -> list[dict]:
    resultados = []
    padres = listar_tanda1(carpeta)
    if not padres:
        print("No hay modelos de tanda1 para apilar.", flush=True)
        return resultados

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

        # Destilación por logits
        print(f"  destilacion_logits sobre {origen}", flush=True)
        alumno = copy.deepcopy(base)
        for p in alumno.parameters():
            p.requires_grad_(True)
        teacher, _ = cargar_baseline()
        ent = entrenar(alumno, device=device, batch=batch, lr=1e-2, teacher=teacher, alpha=0.5)
        resultados.append(guardar_experimento(
            carpeta, "tanda2", "destilacion_logits", alumno,
            "destilación por logits", origen, ent, device_eval,
        ))

        # Destilación por features
        print(f"  destilacion_features sobre {origen}", flush=True)
        alumno = copy.deepcopy(base)
        for p in alumno.parameters():
            p.requires_grad_(True)
        teacher, _ = cargar_baseline()
        try:
            c_s = canales_finales(alumno)
            c_t = canales_finales(teacher)
            alumno.hint_proj = proyector(c_s, c_t)
            ent = entrenar(
                alumno, device=device, batch=batch, lr=1e-2, teacher=teacher, alpha=0.5,
                hint_student=hint_student_fn(alumno.hint_proj),
                hint_teacher=hint_teacher_fn(), beta_hint=0.1,
            )
            # el proyector no va al onnx de clasificación
            del alumno.hint_proj
            resultados.append(guardar_experimento(
                carpeta, "tanda2", "destilacion_features", alumno,
                "destilación por features", origen, ent, device_eval,
            ))
        except Exception as exc:  # noqa: BLE001
            print(f"  destilacion_features falló: {exc}", flush=True)

        # QAT
        print(f"  qat sobre {origen}", flush=True)
        alumno, info = envolver_qat(base)
        for p in alumno.parameters():
            p.requires_grad_(True)
        teacher, _ = cargar_baseline()
        ent = entrenar(alumno, device=device, batch=batch, lr=1e-3, teacher=teacher, alpha=0.5, paciencia=6)
        alumno = desempaquetar_qat(alumno)
        proyectar_int8(alumno)
        resultados.append(guardar_experimento(
            carpeta, "tanda2", "qat", alumno, "QAT + proyección int8", origen, ent, device_eval,
            extras={"detalle": info},
        ))

        # Poda no estructurada encima del modelo ya achicado
        print(f"  poda_no_estructurada sobre {origen}", flush=True)
        alumno, info = poda_no_estructurada(base)
        for p in alumno.parameters():
            p.requires_grad_(True)
        teacher, _ = cargar_baseline()
        ent = entrenar(alumno, device=device, batch=batch, lr=1e-2, teacher=teacher, alpha=0.5, paciencia=6)
        resultados.append(guardar_experimento(
            carpeta, "tanda2", "poda_no_estructurada", alumno,
            "poda no estructurada sobre modelo achicado", origen, ent, device_eval,
            extras={"detalle": info},
        ))

        # Algoritmos que no cambian el grafo: se registran encima del padre
        for algo in ALGORITMOS_SIN_CAMBIO_DE_GRAFO:
            print(f"  {algo} sobre {origen} (sin cambio de grafo)", flush=True)
            alumno = copy.deepcopy(base)
            resultados.append(guardar_experimento(
                carpeta, "tanda2", algo, alumno,
                f"{algo} (registro: evaluar.py no cambia el conteo)",
                origen, {"epocas": 0, "mejor_val": None, "historia": [], "nota": "sin reentrenar"},
                device_eval, saltar_evaluar=True, heredado=heredado,
            ))

    return resultados
