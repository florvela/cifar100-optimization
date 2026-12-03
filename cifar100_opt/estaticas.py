"""MACs y pico de activaciones con las funciones de evaluar.py.

Son las cifras que después va a usar la materia. Si onnx no está
disponible, la medición local sigue con los MACs de perfil.py.
"""

from __future__ import annotations

from pathlib import Path

from cifar100_opt.rutas import ONNX, asegurar_tp_en_path, exigir


def metricas_oficiales(ruta_onnx: Path | None = None) -> dict:
    asegurar_tp_en_path()
    ruta_onnx = exigir(ruta_onnx or ONNX, "el .onnx baseline")
    try:
        import onnx
        from evaluar import (
            _shapes,
            contar_macs,
            contar_parametros,
            ops_no_permitidos,
            pico_activaciones,
            simplificar,
            verificar_interfaz,
        )
    except ImportError as exc:
        return {"disponible": False, "motivo": f"import: {exc}"}

    try:
        modelo = onnx.load(str(ruta_onnx))
        errores = verificar_interfaz(modelo)
        modelo = simplificar(modelo)
        shapes = _shapes(modelo)
        pico, donde = pico_activaciones(modelo, shapes)
        return {
            "disponible": True,
            "parametros": int(contar_parametros(modelo)),
            "macs": int(contar_macs(modelo, shapes)),
            "pico_activaciones_bytes": int(pico),
            "pico_en": donde,
            "ops_no_permitidos": sorted(ops_no_permitidos(modelo)),
            "errores_interfaz": errores,
        }
    except Exception as exc:  # noqa: BLE001 — la corrida local no depende de esto
        return {"disponible": False, "motivo": f"{type(exc).__name__}: {exc}"}
