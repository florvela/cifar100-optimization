"""Cortes que salen de los datos del peso, no de un ancho escrito."""

from __future__ import annotations

import torch


def cuantos_quedar(importancia: torch.Tensor) -> int:
    """Deja los canales por encima del mayor salto relativo de importancia.

    Si la curva es plana, saca sólo el peor. Siempre queda al menos uno.
    """
    n = int(importancia.numel())
    if n <= 1:
        return n
    orden = importancia.detach().float().sort(descending=True).values
    gaps = (orden[:-1] - orden[1:]) / orden[:-1].clamp(min=1e-12)
    quedar = int(gaps.argmax()) + 1
    if quedar >= n:
        quedar = n - 1
    return max(1, quedar)


def indices_a_quedar(importancia: torch.Tensor) -> torch.Tensor:
    quedar = cuantos_quedar(importancia)
    return importancia.detach().topk(quedar).indices.sort().values


def rango_por_singulares(S: torch.Tensor, maximo: int | None = None) -> int:
    """Rango en el mayor salto de los valores singulares, acotado al límite útil."""
    S = S.detach().float().clamp(min=0)
    n = int(S.numel())
    if n <= 1:
        return n
    if maximo is not None:
        n = min(n, max(1, maximo))
        S = S[:n]
    if S.numel() <= 1:
        return int(S.numel())
    gaps = (S[:-1] - S[1:]) / S[:-1].clamp(min=1e-12)
    rango = int(gaps.argmax()) + 1
    if rango >= S.numel():
        rango = max(1, S.numel() - 1)
    return max(1, rango)


def rango_limite(m: int, n: int) -> float:
    """Por encima de este rango factorizar no ahorra parámetros."""
    return m * n / (m + n) if (m + n) else 0.0
