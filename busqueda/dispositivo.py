"""Elige CUDA, Metal o CPU."""

from __future__ import annotations

import torch


def resolver(pedido: str = "auto") -> str:
    pedido = (pedido or "auto").lower()
    if pedido == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if pedido == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("pediste cuda y no está")
    if pedido == "mps" and not (getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()):
        raise RuntimeError("pediste mps y no está")
    return pedido


def batch_para(device: str) -> int:
    return 128 if device == "cuda" else 64
