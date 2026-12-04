"""Tabla de comparación de todos los experimentos de una corrida."""

from __future__ import annotations

import json
from pathlib import Path


def _filas_de(carpeta: Path) -> list[dict]:
    filas = []
    for ruta in sorted(carpeta.rglob("*.json")):
        if ruta.name.endswith(".evaluar.json") or ruta.name in {"tabla.json", "resumen.json"}:
            continue
        if "indice" in ruta.name:
            continue
        try:
            datos = json.loads(ruta.read_text())
        except json.JSONDecodeError:
            continue
        if "evaluacion" not in datos:
            continue
        filas.append(datos)
    return filas


def armar_tabla(carpeta: Path) -> Path:
    filas = _filas_de(carpeta)
    filas.sort(key=lambda f: (f.get("tanda", ""), f.get("origen") or "", f.get("nombre", "")))
    lineas = [
        f"{'tanda':6} {'origen':28} {'nombre':36} {'técnica':22} "
        f"{'int8':7} {'espdlKB':8} {'picoKB':7} {'MACsM':7} niveles"
    ]
    for fila in filas:
        ev = fila.get("evaluacion") or {}
        int8 = ev.get("acc_int8")
        pesos = ev.get("pesos_bytes")
        pico = ev.get("pico_activaciones_bytes")
        macs = ev.get("macs")
        lineas.append(
            f"{str(fila.get('tanda', '')):6} "
            f"{str(fila.get('origen') or '-'):28} "
            f"{str(fila.get('nombre', '')):36} "
            f"{str(fila.get('tecnica', '')):22} "
            f"{(100 * int8) if isinstance(int8, float) else float('nan'):6.2f}% "
            f"{(pesos / 1024) if isinstance(pesos, int) else float('nan'):7.1f} "
            f"{(pico / 1024) if isinstance(pico, int) else float('nan'):6.1f} "
            f"{(macs / 1e6) if isinstance(macs, int) else float('nan'):6.2f} "
            f"{', '.join(fila.get('niveles') or []) or 'ninguno'}"
        )
    texto = "\n".join(lineas) + "\n"
    (carpeta / "tabla.txt").write_text(texto)
    (carpeta / "tabla.json").write_text(json.dumps(filas, indent=2, ensure_ascii=False) + "\n")
    return carpeta / "tabla.txt"


def imprimir_tabla(carpeta: Path) -> None:
    ruta = armar_tabla(carpeta)
    print(ruta.read_text(), flush=True)
