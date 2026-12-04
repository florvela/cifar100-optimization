"""Fine-tuning con la misma forma de entrenar del baseline del curso.

SGD + Nesterov + OneCycle. Para cuando la validación deja de mejorar.
"""

from __future__ import annotations

import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from cifar100_opt.rutas import CACHE, asegurar_tp_en_path


def _datos(device: str):
    asegurar_tp_en_path()
    from datos import cargar_splits, normalizar

    CACHE.mkdir(parents=True, exist_ok=True)
    d = cargar_splits(CACHE)
    xtr = normalizar(d["train"][0])
    ytr = d["train"][1]
    xva = normalizar(d["val"][0])
    yva = d["val"][1]
    return xtr, ytr, xva, yva


@torch.inference_mode()
def exactitud(modelo: nn.Module, x, y, device: str, batch: int) -> float:
    asegurar_tp_en_path()
    from datos import batches

    modelo.eval()
    ok = 0
    for xb, yb in batches(x, y, batch, shuffle=False):
        xb = xb.to(device)
        if device == "cuda":
            xb = xb.contiguous(memory_format=torch.channels_last)
        ok += int((modelo(xb).argmax(1).cpu() == yb).sum())
    return ok / len(y)


def entrenar(
    modelo: nn.Module,
    device: str = "cpu",
    batch: int = 64,
    lr: float = 1e-2,
    wd: float = 5e-4,
    semilla: int = 0,
    teacher: nn.Module | None = None,
    alpha: float = 0.5,
    temperatura: float = 4.0,
    paciencia: int = 8,
    max_epocas: int = 200,
    hint_student=None,
    hint_teacher=None,
    beta_hint: float = 0.0,
) -> dict:
    """Entrena hasta que la val no mejora `paciencia` épocas seguidas."""
    asegurar_tp_en_path()
    from datos import augment, batches

    torch.manual_seed(semilla)
    xtr, ytr, xva, yva = _datos(device)
    dev = torch.device(device)
    usar_amp = device == "cuda"
    modelo.to(dev)
    if usar_amp:
        torch.backends.cudnn.benchmark = True
        modelo.to(memory_format=torch.channels_last)
    if teacher is not None:
        teacher.to(dev).eval()
        if usar_amp:
            teacher.to(memory_format=torch.channels_last)
        for p in teacher.parameters():
            p.requires_grad_(False)

    opt = torch.optim.SGD(modelo.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=wd)
    # OneCycle necesita total_steps; usamos un techo y cortamos antes si hace falta.
    pasos = max_epocas * ((len(ytr) + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=pasos, pct_start=0.05, anneal_strategy="cos",
        div_factor=10, final_div_factor=1000,
    )
    scaler = torch.amp.GradScaler("cuda" if usar_amp else "cpu", enabled=usar_amp)

    mejor = -1.0
    mejor_estado = None
    sin_mejora = 0
    historia = []
    inicio = time.perf_counter()

    for epoca in range(1, max_epocas + 1):
        modelo.train()
        perdida = 0.0
        vistos = 0
        for xb, yb in batches(xtr, ytr, batch, shuffle=True):
            xb = augment(xb).to(dev, non_blocking=usar_amp)
            if usar_amp:
                xb = xb.contiguous(memory_format=torch.channels_last)
            yb = yb.to(dev, non_blocking=usar_amp)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=usar_amp):
                if hint_student is not None:
                    logits, hint_s = hint_student(modelo, xb)
                else:
                    logits = modelo(xb)
                    hint_s = None
                loss = F.cross_entropy(logits, yb)
                if teacher is not None:
                    with torch.no_grad():
                        if hint_teacher is not None:
                            logits_t, hint_t = hint_teacher(teacher, xb)
                        else:
                            logits_t = teacher(xb)
                            hint_t = None
                    kd = F.kl_div(
                        F.log_softmax(logits.float() / temperatura, dim=1),
                        F.softmax(logits_t.float() / temperatura, dim=1),
                        reduction="batchmean",
                    ) * (temperatura ** 2)
                    loss = alpha * kd + (1.0 - alpha) * loss
                    if beta_hint > 0 and hint_s is not None and hint_t is not None:
                        loss = loss + beta_hint * F.mse_loss(hint_s, hint_t)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            if sched._step_count < pasos:  # noqa: SLF001 — OneCycle exige no pasarse
                sched.step()
            perdida += float(loss) * len(yb)
            vistos += len(yb)

        val = exactitud(modelo, xva, yva, device, batch)
        historia.append({"epoca": epoca, "loss": perdida / vistos, "val": val})
        print(
            f"  época {epoca}  loss {perdida / vistos:.3f}  val {val:.4f}  "
            f"({time.perf_counter() - inicio:.0f}s)",
            flush=True,
        )
        if val > mejor + 1e-6:
            mejor = val
            mejor_estado = {k: v.detach().cpu().clone() for k, v in modelo.state_dict().items()}
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                print(f"  paro: {paciencia} épocas sin mejorar la val", flush=True)
                break

    modelo.cpu()
    if mejor_estado is not None:
        modelo.load_state_dict(mejor_estado)
    modelo.eval()
    if teacher is not None:
        teacher.cpu()
    return {
        "epocas": len(historia),
        "mejor_val": mejor if mejor >= 0 else None,
        "historia": historia,
        "lr": lr,
        "paciencia": paciencia,
    }
