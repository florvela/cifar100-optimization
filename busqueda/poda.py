"""Poda estructurada (magnitud / activaciones) y no estructurada.

El ancho de cada etapa sale del salto de importancia, no de un número escrito.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn
from busqueda.corte import indices_a_quedar
from cifar100_opt.rutas import asegurar_tp_en_path


def _l1_filtros(conv: nn.Conv2d) -> torch.Tensor:
    return conv.weight.detach().abs().sum(dim=(1, 2, 3))


def _copiar_bn(origen: nn.BatchNorm2d, destino: nn.BatchNorm2d, idx: torch.Tensor) -> None:
    destino.weight.copy_(origen.weight.detach()[idx])
    destino.bias.copy_(origen.bias.detach()[idx])
    destino.running_mean.copy_(origen.running_mean.detach()[idx])
    destino.running_var.copy_(origen.running_var.detach()[idx])


def _bloques_basic(modelo: nn.Module) -> list:
    asegurar_tp_en_path()
    from modelos import Basic

    return [m for m in modelo.modules() if isinstance(m, Basic)]


def _anchos_desde_modelo(modelo: nn.Module) -> tuple[int, int, int]:
    bloques = _bloques_basic(modelo)
    if len(bloques) != 27:
        raise RuntimeError(f"esperaba 27 bloques Basic, hay {len(bloques)}")
    return (
        bloques[0].c2[0].out_channels,
        bloques[9].c2[0].out_channels,
        bloques[18].c2[0].out_channels,
    )


def _importancia_etapa(bloques: list, slice_bloques: slice, stem_conv: nn.Conv2d | None) -> torch.Tensor:
    """Importancia de cada canal de salida de la etapa (compartido por el atajo)."""
    acc = None
    if stem_conv is not None:
        acc = _l1_filtros(stem_conv)
    for bloque in bloques[slice_bloques]:
        imp = _l1_filtros(bloque.c2[0])
        acc = imp if acc is None else acc + imp
        if bloque.atajo is not None:
            acc = acc + _l1_filtros(bloque.atajo[0])
    assert acc is not None
    return acc


def _importancia_activaciones_etapa(modelo, device: str, batches_calib: int = 16) -> list[torch.Tensor]:
    """Activación media por canal de salida de cada etapa (stem + 3 etapas)."""
    asegurar_tp_en_path()
    from datos import batches, cargar_splits, normalizar
    from cifar100_opt.rutas import CACHE

    CACHE.mkdir(parents=True, exist_ok=True)
    d = cargar_splits(CACHE)
    xva = normalizar(d["val"][0])
    yva = d["val"][1]
    bloques = _bloques_basic(modelo)
    stem = modelo.features[0][0]
    targets = {
        "stem": stem,
        "e1": bloques[8].c2[0],
        "e2": bloques[17].c2[0],
        "e3": bloques[26].c2[0],
    }
    sums = {k: None for k in targets}
    count = 0
    capturas = {}

    hooks = []
    for nombre, modulo in targets.items():
        def make_hook(key):
            def hook(_m, _i, out):
                capturas[key] = out.detach()
            return hook
        hooks.append(modulo.register_forward_hook(make_hook(nombre)))

    modelo.to(device).eval()
    with torch.inference_mode():
        for i, (xb, _) in enumerate(batches(xva, yva, 64, shuffle=False)):
            if i >= batches_calib:
                break
            modelo(xb.to(device))
            for key, tensor in capturas.items():
                media = tensor.abs().mean(dim=(0, 2, 3)).cpu()
                sums[key] = media if sums[key] is None else sums[key] + media
            count += 1
    for h in hooks:
        h.remove()
    modelo.cpu()
    return [sums[k] / count for k in ("stem", "e1", "e2", "e3")]


def recortar_por_importancias(
    modelo: nn.Module,
    imp_stem: torch.Tensor,
    imp_e1: torch.Tensor,
    imp_e2: torch.Tensor,
    imp_e3: torch.Tensor,
) -> tuple[nn.Module, dict]:
    """Arma una ResNet-56 más angosta según los índices que marca cada importancia."""
    asegurar_tp_en_path()
    from modelos import construir, resnet_cifar

    idx0 = indices_a_quedar(imp_stem)
    idx1 = indices_a_quedar(imp_e1)
    # stem y etapa 1 comparten el ancho del residual de 32×32
    # Usamos el corte más agresivo (menos canales) entre stem y e1 para mantener consistencia
    if idx0.numel() != idx1.numel() or not torch.equal(idx0, idx1):
        # Tomamos la intersección por ranking: nos quedamos con los de e1 (salida de etapa)
        # y también aplicamos ese ancho al stem.
        idx_stage1 = indices_a_quedar(imp_e1 if imp_e1.numel() == imp_stem.numel() else imp_stem)
        if imp_e1.numel() == imp_stem.numel():
            # promedio de importancias para un único ranking compartido
            idx_stage1 = indices_a_quedar(imp_stem + imp_e1)
        idx0 = idx_stage1
        idx1 = idx_stage1
    idx2 = indices_a_quedar(imp_e2)
    idx3 = indices_a_quedar(imp_e3)
    anchos = (int(idx1.numel()), int(idx2.numel()), int(idx3.numel()))
    destino = construir(resnet_cifar(9, anchos))
    origen_bloques = _bloques_basic(modelo)
    destino_bloques = _bloques_basic(destino)
    stem_o = modelo.features[0]
    stem_d = destino.features[0]

    with torch.no_grad():
        for p in destino.parameters():
            p.fill_(float("nan"))
        # stem: RGB → stage1
        stem_d[0].weight.copy_(stem_o[0].weight.detach()[idx1])
        _copiar_bn(stem_o[1], stem_d[1], idx1)

        for i, (bo, bd) in enumerate(zip(origen_bloques, destino_bloques)):
            if i < 9:
                in_idx, out_idx = idx1, idx1
            elif i == 9:
                in_idx, out_idx = idx1, idx2
            elif i < 18:
                in_idx, out_idx = idx2, idx2
            elif i == 18:
                in_idx, out_idx = idx2, idx3
            else:
                in_idx, out_idx = idx3, idx3

            # Basic: c1 es cin→cout y c2 es cout→cout. El ancho del bloque es out_idx.
            bd.c1[0].weight.copy_(bo.c1[0].weight.detach()[out_idx][:, in_idx])
            _copiar_bn(bo.c1[1], bd.c1[1], out_idx)
            bd.c2[0].weight.copy_(bo.c2[0].weight.detach()[out_idx][:, out_idx])
            _copiar_bn(bo.c2[1], bd.c2[1], out_idx)
            if bo.atajo is not None and bd.atajo is not None:
                bd.atajo[0].weight.copy_(bo.atajo[0].weight.detach()[out_idx][:, in_idx])
                _copiar_bn(bo.atajo[1], bd.atajo[1], out_idx)

        destino.fc.weight.copy_(modelo.fc.weight.detach()[:, idx3])
        destino.fc.bias.copy_(modelo.fc.bias.detach())

        for p in destino.parameters():
            if not torch.isfinite(p).all():
                raise RuntimeError("quedaron NaN al podar")

    info = {
        "anchos": list(anchos),
        "canales_stem_etapa1": int(idx1.numel()),
        "canales_etapa2": int(idx2.numel()),
        "canales_etapa3": int(idx3.numel()),
    }
    destino.eval()
    return destino, info


def poda_magnitud(modelo: nn.Module) -> tuple[nn.Module, dict]:
    modelo = copy.deepcopy(modelo).cpu().eval()
    bloques = _bloques_basic(modelo)
    stem = modelo.features[0][0]
    imp_stem = _l1_filtros(stem)
    imp_e1 = _importancia_etapa(bloques, slice(0, 9), None)
    imp_e2 = _importancia_etapa(bloques, slice(9, 18), None)
    imp_e3 = _importancia_etapa(bloques, slice(18, 27), None)
    # stem y e1 mismos canales
    if imp_stem.numel() == imp_e1.numel():
        imp_e1 = imp_stem + imp_e1
        imp_stem = imp_e1
    return recortar_por_importancias(modelo, imp_stem, imp_e1, imp_e2, imp_e3)


def poda_activaciones(modelo: nn.Module, device: str = "cpu") -> tuple[nn.Module, dict]:
    modelo = copy.deepcopy(modelo).cpu().eval()
    imp_stem, imp_e1, imp_e2, imp_e3 = _importancia_activaciones_etapa(modelo, device)
    if imp_stem.numel() == imp_e1.numel():
        mezcla = imp_stem + imp_e1
        imp_stem, imp_e1 = mezcla, mezcla
    return recortar_por_importancias(modelo, imp_stem, imp_e1, imp_e2, imp_e3)


def poda_no_estructurada(modelo: nn.Module) -> tuple[nn.Module, dict]:
    """Pone a cero los pesos de menor magnitud. El grafo no se achica para evaluar.py."""
    modelo = copy.deepcopy(modelo).cpu()
    quitados = 0
    totales = 0
    for modulo in modelo.modules():
        if isinstance(modulo, (nn.Conv2d, nn.Linear)):
            peso = modulo.weight.detach().abs().flatten()
            n = peso.numel()
            if n < 2:
                continue
            # corte por salto en la magnitud de los pesos
            from busqueda.corte import cuantos_quedar

            quedar = cuantos_quedar(peso)
            umbral = peso.topk(quedar).values.min()
            mascara = modulo.weight.detach().abs() >= umbral
            quitados += int((~mascara).sum())
            totales += n
            with torch.no_grad():
                modulo.weight.mul_(mascara.float())
    modelo.eval()
    return modelo, {"pesos_puestos_a_cero": quitados, "pesos_totales": totales, "fraccion_cero": quitados / max(totales, 1)}
