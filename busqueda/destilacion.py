"""Destilación por logits y por features (FitNets)."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn


def proyector(student_channels: int, teacher_channels: int) -> nn.Module:
    return nn.Sequential(
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(student_channels, teacher_channels),
    )


def hint_student_fn(proy: nn.Module):
    def fn(modelo, x):
        # el modelo ya tiene hook vía wrapper externo; usamos forward normal + features
        feats = modelo.features(x)
        logits = modelo.fc(torch.flatten(modelo.pool(feats), 1))
        hint = proy(feats)
        return logits, hint
    return fn


def hint_teacher_fn():
    def fn(modelo, x):
        feats = modelo.features(x)
        logits = modelo.fc(torch.flatten(modelo.pool(feats), 1))
        hint = torch.flatten(nn.functional.adaptive_avg_pool2d(feats, 1), 1)
        return logits, hint
    return fn


def canales_finales(modelo: nn.Module) -> int:
    return modelo.fc.in_features if isinstance(modelo.fc, nn.Linear) else modelo.fc[0].in_features
