"""Datos, entrenamiento corto y medición compartidos.

Las pruebas usan train para aprender y val para elegir el mejor época.
El test de 10 000 imágenes no se toca.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from cifar100_opt.rutas import CACHE, RESULTADOS, asegurar_tp_en_path

# Misma familia que el baseline, más angosta y más corta.
# El pico de activaciones del baseline está en mapas de 32×32×16;
# con 8 canales ese mapa baja a la mitad.
CFG_CHICA = {
    "stem": (8, 1),
    "stages": [
        ("basic", 8, 2, 1, 1),
        ("basic", 16, 2, 2, 1),
        ("basic", 32, 2, 2, 1),
    ],
}

_DATOS: dict | None = None
_CARPETA: Path | None = None
_CORRIDA: dict = {}


def parser_comun(descripcion: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=descripcion)
    parser.add_argument("--epocas", type=int, default=2, help="épocas de entrenamiento o fine-tuning")
    parser.add_argument("--batch", type=int, default=None, help="por defecto 128 en CUDA y 64 en CPU o MPS")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda o mps")
    parser.add_argument("--semilla", type=int, default=0)
    return parser


def resolver_dispositivo(pedido: str) -> str:
    pedido = (pedido or "auto").lower()
    if pedido == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if pedido == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("Se pidió cuda y esta máquina no tiene GPU CUDA.")
    if pedido == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Se pidió mps y Metal no está disponible.")
    return pedido


def anunciar_dispositivo(device: str, batch: int) -> None:
    if device == "cuda":
        nombre = torch.cuda.get_device_name(0)
        memoria = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        print(f"GPU CUDA: {nombre} ({memoria:.1f} GB). Batch {batch}. AMP float16.", flush=True)
        return
    if device == "mps":
        print(f"GPU Metal (MPS). Batch {batch}.", flush=True)
        return
    print(f"CPU. Batch {batch}. Hilos de PyTorch: {torch.get_num_threads()}.", flush=True)


def preparar_opciones(args: argparse.Namespace) -> dict:
    device = resolver_dispositivo(args.device)
    batch = args.batch if args.batch is not None else (128 if device == "cuda" else 64)
    anunciar_dispositivo(device, batch)
    _CORRIDA["device"] = device
    _CORRIDA["batch"] = batch
    return {
        "epocas": args.epocas,
        "batch": batch,
        "device": device,
        "semilla": args.semilla,
    }


def usar_corrida(carpeta: Path, epocas: int, solo: str | None = None) -> Path:
    """Sigue en una carpeta que ya tiene modelos de las mismas épocas."""
    global _CARPETA
    _CARPETA = carpeta
    _CORRIDA.clear()
    _CORRIDA.update({
        "epocas": epocas,
        "solo": solo,
        "carpeta": str(carpeta),
        "cuando": carpeta.name.split("_epocas-")[0],
    })
    return carpeta


def iniciar_corrida(epocas: int, solo: str | None = None) -> Path:
    """Crea una carpeta nueva. Otra cantidad de épocas no reutiliza esta."""
    global _CARPETA
    momento = datetime.now().strftime("%Y%m%d-%H%M%S")
    nombre = f"{momento}_epocas-{epocas}"
    if solo:
        nombre += f"_{solo}"
    base = RESULTADOS / "optimizaciones"
    carpeta = base / nombre
    repetida = 2
    while carpeta.exists():
        carpeta = base / f"{nombre}-{repetida}"
        repetida += 1
    carpeta.mkdir(parents=True)
    _CARPETA = carpeta
    _CORRIDA.clear()
    _CORRIDA.update({"epocas": epocas, "solo": solo, "carpeta": str(carpeta), "cuando": momento})
    return carpeta


def carpeta_corrida() -> Path:
    if _CARPETA is None:
        return iniciar_corrida(0)
    return _CARPETA


def lanzar(ejecutar) -> None:
    """Punto de entrada para correr un solo módulo."""
    import sys
    args = parser_comun(ejecutar.__doc__ or "").parse_args()
    iniciar_corrida(args.epocas)
    resultado = ejecutar(preparar_opciones(args))
    sys.exit(0 if "error" not in resultado else 1)


def preparar_datos() -> dict:
    """Normaliza train y val una sola vez. No carga el test."""
    global _DATOS
    if _DATOS is not None:
        return _DATOS
    asegurar_tp_en_path()
    from datos import cargar_splits, normalizar

    CACHE.mkdir(parents=True, exist_ok=True)
    print(f"  datos: train y val (caché {CACHE})", flush=True)
    splits = cargar_splits(CACHE)
    _DATOS = {
        "xtr": normalizar(splits["train"][0]),
        "ytr": splits["train"][1],
        "xva": normalizar(splits["val"][0]),
        "yva": splits["val"][1],
    }
    return _DATOS


@torch.inference_mode()
def exactitud(modelo: nn.Module, x: torch.Tensor, y: torch.Tensor, device: str, batch: int) -> float:
    asegurar_tp_en_path()
    from datos import batches

    dev = torch.device(device)
    modelo.eval()
    correctos = 0
    for lote_x, lote_y in batches(x, y, batch, shuffle=False):
        lote = lote_x.to(dev)
        if dev.type == "cuda":
            lote = lote.contiguous(memory_format=torch.channels_last)
        pred = modelo(lote).argmax(1)
        correctos += int((pred.cpu() == lote_y).sum())
    return correctos / len(y)


def entrenar(
    modelo: nn.Module,
    epocas: int,
    lr: float,
    device: str = "cpu",
    batch: int = 64,
    semilla: int = 0,
    teacher: nn.Module | None = None,
    alpha: float = 0.9,
    temperatura: float = 4.0,
    wd: float = 5e-4,
) -> dict:
    """SGD con el receta del curso (momentum, nesterov, OneCycle). Guarda la mejor época de val."""
    asegurar_tp_en_path()
    from datos import augment, batches

    torch.manual_seed(semilla)
    if epocas <= 0:
        modelo.cpu().eval()
        return {"epocas": 0, "mejor_val": None, "historia": [], "lr": lr}

    datos = preparar_datos()
    dev = torch.device(device)
    usar_amp = dev.type == "cuda"
    if usar_amp:
        torch.backends.cudnn.benchmark = True
    modelo.to(dev)
    if usar_amp:
        modelo.to(memory_format=torch.channels_last)
    if teacher is not None:
        teacher.to(dev).eval()
        if usar_amp:
            teacher.to(memory_format=torch.channels_last)
        for parametro in teacher.parameters():
            parametro.requires_grad_(False)

    def subir(tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.to(dev, non_blocking=usar_amp)
        if usar_amp and tensor.ndim == 4:
            tensor = tensor.contiguous(memory_format=torch.channels_last)
        return tensor

    opt = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    scaler = torch.amp.GradScaler(dev.type, enabled=usar_amp)
    pasos = epocas * ((len(datos["ytr"]) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=pasos, pct_start=0.05, anneal_strategy="cos",
        div_factor=10, final_div_factor=1000,
    )

    mejor = -1.0
    mejor_estado = None
    historia = []
    inicio = time.perf_counter()
    for epoca in range(1, epocas + 1):
        modelo.train()
        perdida = 0.0
        vistos = 0
        for lote_x, lote_y in batches(datos["xtr"], datos["ytr"], batch, shuffle=True):
            lote_x = subir(augment(lote_x))
            lote_y = lote_y.to(dev, non_blocking=usar_amp)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=usar_amp):
                logits = modelo(lote_x)
                loss = F.cross_entropy(logits, lote_y)
                if teacher is not None:
                    with torch.no_grad():
                        logits_teacher = teacher(lote_x)
                    kd = F.kl_div(
                        F.log_softmax(logits.float() / temperatura, dim=1),
                        F.softmax(logits_teacher.float() / temperatura, dim=1),
                        reduction="batchmean",
                    ) * temperatura ** 2
                    loss = alpha * kd + (1.0 - alpha) * loss
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            perdida += float(loss) * len(lote_y)
            vistos += len(lote_y)
        val = exactitud(modelo, datos["xva"], datos["yva"], device, batch)
        historia.append({"epoca": epoca, "loss": perdida / vistos, "val": val})
        print(
            f"  época {epoca}/{epocas}  loss {perdida / vistos:.3f}  val {val:.4f}  "
            f"({time.perf_counter() - inicio:.0f}s)",
            flush=True,
        )
        if val > mejor:
            mejor = val
            mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}

    modelo.cpu()
    if mejor_estado is not None:
        modelo.load_state_dict(mejor_estado)
    modelo.eval()
    if teacher is not None:
        teacher.cpu()
    return {"epocas": epocas, "mejor_val": mejor, "historia": historia, "lr": lr}


def chequear_salida(modelo: nn.Module) -> None:
    modelo.eval()
    with torch.inference_mode():
        salida = modelo(torch.zeros(1, 3, 32, 32))
    if tuple(salida.shape) != (1, 100) or not torch.isfinite(salida).all():
        raise RuntimeError(f"la salida debería ser [1, 100] finita y es {tuple(salida.shape)}")


def medir(modelo: nn.Module, nombre: str, device: str = "cpu") -> dict:
    """Exporta .pth y .onnx y mide tamaño, MACs, pico, latencia y accuracy de val."""
    from cifar100_opt.accuracy import accuracy_val
    from cifar100_opt.estaticas import metricas_oficiales
    from cifar100_opt.latencia import medir_latencia
    from cifar100_opt.perfil import perfilar
    from cifar100_opt.tamano import medir_tamano

    asegurar_tp_en_path()
    from modelos import exportar_onnx

    chequear_salida(modelo)
    carpeta = carpeta_corrida()
    ruta_pth = carpeta / f"{nombre}.pth"
    ruta_onnx = carpeta / f"{nombre}.onnx"
    torch.save({"nombre": nombre, "state_dict": modelo.state_dict()}, ruta_pth)
    exportar_onnx(modelo, ruta_onnx)

    perfil = perfilar(modelo)
    oficial = metricas_oficiales(ruta_onnx)
    tamano = medir_tamano(modelo, ruta_pth, ruta_onnx)
    latencia = medir_latencia(
        modelo, device=device, repeticiones=50, warmup=20 if str(device).startswith("cuda") else 10,
    )
    acc = accuracy_val(modelo, batch=128, device=device)
    macs = oficial["macs"] if oficial.get("disponible") else perfil["macs"]
    return {
        "parametros_pytorch": perfil["parametros"],
        "parametros_onnx": oficial.get("parametros"),
        "macs": macs,
        "macs_pytorch": perfil["macs"],
        "pico_activaciones_bytes": oficial.get("pico_activaciones_bytes"),
        "pico_en": oficial.get("pico_en"),
        "ops_no_permitidos": oficial.get("ops_no_permitidos"),
        "accuracy_val": acc["top1"],
        "latencia_ms": latencia["ms_por_imagen"],
        "latencia_device": latencia["device"],
        "pth": str(ruta_pth),
        "onnx": str(ruta_onnx),
        "pth_bytes": tamano["pth_bytes"],
        "onnx_bytes": tamano["onnx_bytes"],
        "por_resolucion": perfil["por_resolucion"],
    }


def _jsonable(valor):
    if isinstance(valor, Path):
        return str(valor)
    if isinstance(valor, tuple):
        return [_jsonable(parte) for parte in valor]
    if isinstance(valor, dict):
        return {clave: _jsonable(contenido) for clave, contenido in valor.items()}
    if isinstance(valor, list):
        return [_jsonable(parte) for parte in valor]
    return valor


def anotar_indice(registro: dict) -> None:
    """Agrega una línea. No reescribe corridas anteriores."""
    ruta = RESULTADOS / "optimizaciones" / "indice.jsonl"
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("a", encoding="utf-8") as archivo:
        archivo.write(json.dumps(_jsonable(registro), ensure_ascii=False) + "\n")


def cerrar(resultado: dict) -> dict:
    carpeta = carpeta_corrida()
    resultado.setdefault("epocas_pedidas", _CORRIDA.get("epocas"))
    resultado.setdefault("device", _CORRIDA.get("device"))
    resultado.setdefault("batch", _CORRIDA.get("batch"))
    resultado["carpeta"] = str(carpeta)
    ruta = carpeta / f"{resultado['nombre']}.json"
    ruta.write_text(json.dumps(_jsonable(resultado), indent=2, ensure_ascii=False) + "\n")
    resultado["json"] = str(ruta)
    print(texto(resultado), flush=True)
    print(f"  guardado en {ruta}", flush=True)
    return resultado


def texto(resultado: dict) -> str:
    if "error" in resultado:
        return f"{resultado['nombre']}: falló ({resultado['error']})"
    macs = resultado.get("macs") or 0
    pico = resultado.get("pico_activaciones_bytes")
    pico_txt = f"{pico / 1024:.1f} KB" if pico else "sin pico"
    acc = resultado.get("accuracy_val")
    acc_txt = f"{100 * acc:.2f} % val" if isinstance(acc, float) else "sin accuracy"
    return (
        f"{resultado['nombre']}: {resultado.get('parametros_pytorch', 0):,} params   "
        f"{macs / 1e6:.2f} M MACs   {pico_txt}   {acc_txt}   "
        f"{resultado.get('latencia_ms', 0):.2f} ms"
    )
