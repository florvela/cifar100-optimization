"""Factorización de convs y de la capa lineal.

El rango sale del salto de los valores singulares, acotado al límite que
todavía ahorra parámetros.
"""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from busqueda.corte import rango_limite, rango_por_singulares


def _tucker2(conv: nn.Conv2d) -> nn.Module | None:
    peso = conv.weight.data
    cout, cin, kh, kw = peso.shape
    if conv.groups != 1 or (kh, kw) == (1, 1):
        return None
    u_out_full = torch.linalg.svd(peso.reshape(cout, -1), full_matrices=False)[0]
    s_out = torch.linalg.svdvals(peso.reshape(cout, -1))
    u_in_full = torch.linalg.svd(peso.permute(1, 0, 2, 3).reshape(cin, -1), full_matrices=False)[0]
    s_in = torch.linalg.svdvals(peso.permute(1, 0, 2, 3).reshape(cin, -1))

    max_out = max(1, int(rango_limite(cout, cin * kh * kw)))
    max_in = max(1, int(rango_limite(cin, cout * kh * kw)))
    rango_out = min(rango_por_singulares(s_out, max_out), cout)
    rango_in = min(rango_por_singulares(s_in, max_in), cin)
    costo_nuevo = cin * rango_in + rango_in * rango_out * kh * kw + rango_out * cout
    if costo_nuevo >= cout * cin * kh * kw:
        return None

    u_out = u_out_full[:, :rango_out]
    u_in = u_in_full[:, :rango_in]
    nucleo = torch.einsum("oihw,or,is->rshw", peso, u_out, u_in)
    entrada = nn.Conv2d(cin, rango_in, 1, bias=False)
    medio = nn.Conv2d(rango_in, rango_out, (kh, kw), stride=conv.stride, padding=conv.padding, bias=False)
    salida = nn.Conv2d(rango_out, cout, 1, bias=False)
    with torch.no_grad():
        entrada.weight.copy_(u_in.T.reshape(rango_in, cin, 1, 1))
        medio.weight.copy_(nucleo)
        salida.weight.copy_(u_out.reshape(cout, rango_out, 1, 1))
    return nn.Sequential(entrada, medio, salida)


def aplicar_tucker(modelo: nn.Module) -> tuple[nn.Module, dict]:
    modelo = copy.deepcopy(modelo).cpu()
    # Primero listamos los Sequential conv-bn del grafo original; si
    # factorizamos al vuelo, modules() volvería a entrar en las piezas nuevas.
    objetivos = []
    for modulo in modelo.modules():
        for nombre, hijo in list(modulo.named_children()):
            if isinstance(hijo, nn.Sequential) and hijo and isinstance(hijo[0], nn.Conv2d):
                if hijo[0].kernel_size != (1, 1) and hijo[0].groups == 1:
                    objetivos.append((modulo, nombre, hijo))
    cambiadas = 0
    for modulo, nombre, hijo in objetivos:
        reemplazo = _tucker2(hijo[0])
        if reemplazo is None:
            continue
        setattr(modulo, nombre, nn.Sequential(reemplazo, *list(hijo.children())[1:]))
        cambiadas += 1
    modelo.eval()
    return modelo, {"convs_factorizadas": cambiadas}


def _factorizar_linear(linear: nn.Linear) -> nn.Sequential | None:
    W = linear.weight.detach()
    m, n = W.shape
    limite = int(rango_limite(m, n))
    if limite <= 1:
        return None
    U, S, Vt = torch.linalg.svd(W, full_matrices=False)
    rango = min(rango_por_singulares(S, limite), limite)
    if rango >= min(m, n) or rango * (m + n) >= m * n:
        return None
    capa1 = nn.Linear(n, rango, bias=False)
    capa2 = nn.Linear(rango, m, bias=linear.bias is not None)
    with torch.no_grad():
        capa1.weight.copy_(Vt[:rango])
        capa2.weight.copy_(U[:, :rango] * S[:rango])
        if linear.bias is not None:
            capa2.bias.copy_(linear.bias.detach())
    return nn.Sequential(capa1, capa2)


def aplicar_svd_fc(modelo: nn.Module) -> tuple[nn.Module, dict]:
    modelo = copy.deepcopy(modelo).cpu()
    if not isinstance(modelo.fc, nn.Linear):
        return modelo, {"fc_factorizada": False}
    nuevo = _factorizar_linear(modelo.fc)
    if nuevo is None:
        return modelo, {"fc_factorizada": False}
    modelo.fc = nuevo
    modelo.eval()
    return modelo, {"fc_factorizada": True}


def reemplazar_bloques(modelo: nn.Module, tipo: str) -> tuple[nn.Module, dict]:
    """Reconstruye la misma profundidad con bloques dws o ir (factorización al diseñar / NAS)."""
    asegurar = __import__("cifar100_opt.rutas", fromlist=["asegurar_tp_en_path"]).asegurar_tp_en_path
    asegurar()
    from modelos import construir

    bloques = []
    from modelos import Basic
    for m in modelo.modules():
        if isinstance(m, Basic):
            bloques.append(m)
    if len(bloques) != 27:
        raise RuntimeError("sólo factorizo / busco sobre ResNet-56 de 27 Basic")
    a = bloques[0].c2[0].out_channels
    b = bloques[9].c2[0].out_channels
    c = bloques[18].c2[0].out_channels
    cfg = {
        "stem": (a, 1),
        "stages": [(tipo, a, 9, 1, 1 if tipo != "ir" else 4),
                   (tipo, b, 9, 2, 1 if tipo != "ir" else 4),
                   (tipo, c, 9, 2, 1 if tipo != "ir" else 4)],
    }
    nuevo = construir(cfg)
    nuevo.eval()
    return nuevo, {"cfg": cfg, "tipo_bloque": tipo}
