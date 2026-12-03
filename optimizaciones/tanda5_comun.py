"""Arma una ResNet-56 podada y la ajusta. No cambia la profundidad."""

from __future__ import annotations

import json

from cifar100_opt.modelo import cargar_baseline
from cifar100_opt.rutas import REGLAS, asegurar_tp_en_path
from optimizaciones.tanda4_comun import epocas_pedidas

TEMPERATURA = 4.0
LR = 1e-2
OVERHEAD_BYTES = 24 * 1024


def construir(receta: dict):
    from optimizaciones.factorizacion import aplicar as factorizar
    from optimizaciones.poda import aplicar as podar_interno
    from optimizaciones.tanda4_poda import recortar

    modelo, info = recortar(tuple(receta["anchos"]))
    quitados = podar_interno(modelo, float(receta["fraccion"])) if receta["fraccion"] else 0
    factorizadas = factorizar(modelo, float(receta["tucker"])) if receta["tucker"] else 0
    return modelo, info, quitados, factorizadas


def recursos(modelo) -> dict:
    """MACs, pico y tamaño estimado. El tamaño es parámetros + 24 KB, no el .espdl."""
    import os
    import tempfile
    from pathlib import Path

    from cifar100_opt.estaticas import metricas_oficiales

    asegurar_tp_en_path()
    from modelos import exportar_onnx

    fd, nombre = tempfile.mkstemp(suffix=".onnx")
    ruta = Path(nombre)
    try:
        os.close(fd)
        exportar_onnx(modelo, ruta)
        met = metricas_oficiales(ruta)
    finally:
        ruta.unlink(missing_ok=True)
    if not met.get("disponible"):
        raise RuntimeError(f"no pude medir el grafo: {met.get('motivo')}")
    if met["ops_no_permitidos"]:
        raise RuntimeError(f"ops fuera de ESP-DL: {met['ops_no_permitidos']}")
    tam = int(met["parametros"]) + OVERHEAD_BYTES
    niveles = json.loads(REGLAS.read_text())["niveles"]
    entran = [
        nivel["nombre"]
        for nivel in niveles
        if met["macs"] <= nivel["macs_max"]
        and met["pico_activaciones_bytes"] <= nivel["activ_max"]
        and tam <= nivel["pesos_max"]
    ]
    return {
        "macs": met["macs"],
        "pico_activaciones_bytes": met["pico_activaciones_bytes"],
        "parametros": met["parametros"],
        "tamano_estimado_bytes": tam,
        "niveles_por_recursos": entran,
    }


def _proyectar_y_ajustar(modelo, teacher, epocas_base: int, device: str, batch: int, semilla: int, alpha: float) -> dict:
    from optimizaciones.comun import entrenar
    from optimizaciones.cuantizacion import cuantizar_pesos

    cuantizar_pesos(modelo)
    extra = min(12, max(8, epocas_base // 5))
    ajuste = entrenar(
        modelo, epocas=extra, lr=1e-3, device=device, batch=batch, semilla=semilla,
        teacher=teacher, alpha=alpha, temperatura=TEMPERATURA,
    )
    cuantizar_pesos(modelo)
    return ajuste


def ejecutar_receta(receta: dict, opciones: dict | None = None) -> dict:
    from optimizaciones.comun import cerrar, entrenar, medir

    opciones = opciones or {}
    epocas = epocas_pedidas(opciones, int(receta["epocas"]))
    device = opciones.get("device", "cpu")
    alpha = float(receta["alpha"])
    print(
        f"\n=== {receta['nombre']}: anchos {receta['anchos']}, "
        f"poda interna {receta['fraccion']}, tucker {receta['tucker']}, "
        f"alpha {alpha}, qat {receta['qat']}, {epocas} épocas ===",
        flush=True,
    )
    modelo, info, quitados, factorizadas = construir(receta)
    presupuesto = recursos(modelo)
    print(
        f"  {presupuesto['macs'] / 1e6:.2f} M MACs, "
        f"{presupuesto['pico_activaciones_bytes'] / 1024:.1f} KB, "
        f"tamaño estimado {presupuesto['tamano_estimado_bytes'] / 1024:.1f} KB, "
        f"recursos de {presupuesto['niveles_por_recursos'] or 'ningún nivel'}",
        flush=True,
    )
    if not presupuesto["niveles_por_recursos"]:
        raise RuntimeError(
            "recursos: MACs, pico o tamaño estimado no entran en ningún nivel "
            f"({presupuesto['macs']} MACs, {presupuesto['pico_activaciones_bytes']} B, "
            f"{presupuesto['tamano_estimado_bytes']} B)"
        )
    teacher = None
    if alpha > 0:
        teacher, _ = cargar_baseline()
    entrenamiento = entrenar(
        modelo, epocas=epocas, lr=LR, device=device,
        batch=int(opciones.get("batch", 64)), semilla=int(opciones.get("semilla", 0)),
        teacher=teacher, alpha=alpha, temperatura=TEMPERATURA,
    )
    ajuste_qat = None
    if receta["qat"]:
        print("  proyección int8 y ajuste corto, al estilo TQT / QAT", flush=True)
        ajuste_qat = _proyectar_y_ajustar(
            modelo, teacher, epocas, device,
            int(opciones.get("batch", 64)), int(opciones.get("semilla", 0)), alpha,
        )
    medido = medir(modelo, receta["nombre"], device=device)
    return cerrar({
        "nombre": receta["nombre"],
        "tecnica": "poda de canales de la ResNet-56, con poda interna y Tucker si la receta los pide",
        "anchos": list(receta["anchos"]),
        "fraccion_interna": receta["fraccion"],
        "tucker": receta["tucker"],
        "alpha": alpha,
        "qat": receta["qat"],
        "canales_internos_quitados": quitados,
        "convs_factorizadas": factorizadas,
        "poda": info,
        "presupuesto_antes_de_entrenar": presupuesto,
        "arranque": "filtros de la ResNet-56 baseline",
        "entrenamiento": entrenamiento,
        "ajuste_qat": ajuste_qat,
        **medido,
    })
