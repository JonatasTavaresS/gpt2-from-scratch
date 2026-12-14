"""Funções auxiliares de treino: otimizador, scheduler, avaliação (BPB), checkpoints e hash."""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import torch
import torch.nn.functional as F


def desembrulhar_modelo(model: torch.nn.Module) -> torch.nn.Module:
    """Se o modelo foi compilado com torch.compile, devolve o modelo original por dentro."""
    return getattr(model, "_orig_mod", model)


def criar_otimizador(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float = 0.1,
    use_fused: bool = True,
) -> torch.optim.AdamW:
    """Cria AdamW aplicando weight decay APENAS nos pesos 2D+ (como no Apêndice D do livro).

    Vetores 1D (bias e escalas de LayerNorm/RMSNorm) ficam com weight_decay=0.0.
    Quando `use_fused=True` em CUDA, usa a implementação fundida mais rápida do PyTorch.
    """
    com_decay = []
    sem_decay = []
    for _, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim >= 2:
            com_decay.append(param)
        else:
            sem_decay.append(param)

    grupos = [
        {"params": com_decay, "weight_decay": weight_decay},
        {"params": sem_decay, "weight_decay": 0.0},
    ]

    em_cuda = any(p.is_cuda for p in model.parameters())
    fused_ok = use_fused and em_cuda
    try:
        return torch.optim.AdamW(grupos, lr=lr, betas=(0.9, 0.95), fused=fused_ok)
    except TypeError:
        return torch.optim.AdamW(grupos, lr=lr, betas=(0.9, 0.95))


def calcular_lr(
    passo: int,
    total_passos: int,
    lr_max: float,
    lr_min: float,
    warmup_passos: int,
) -> float:
    """Warmup linear seguido de decaimento cosseno (Apêndice D do livro)."""
    if warmup_passos > 0 and passo < warmup_passos:
        return lr_max * (passo + 1) / warmup_passos

    if passo >= total_passos:
        return lr_min

    progresso = (passo - warmup_passos) / max(1, total_passos - warmup_passos)
    cosseno = 0.5 * (1.0 + math.cos(math.pi * progresso))
    return lr_min + (lr_max - lr_min) * cosseno


def aplicar_lr(optimizer: torch.optim.Optimizer, lr: float) -> None:
    """Atualiza a taxa de aprendizado em todos os grupos do otimizador."""
    for grupo in optimizer.param_groups:
        grupo["lr"] = lr


@torch.no_grad()
def avaliar_modelo(
    model: torch.nn.Module,
    loader,
    bytes_por_token: torch.Tensor,
    device: torch.device,
    use_amp: bool = False,
    max_lotes: int | None = None,
) -> dict[str, float]:
    """Calcula loss média, perplexidade e Bits por Byte (BPB) em um DataLoader."""
    was_training = model.training
    model.eval()

    soma_loss = 0.0
    soma_tokens = 0
    soma_bytes = 0

    for k, (xb, yb) in enumerate(loader):
        if max_lotes is not None and k >= max_lotes:
            break
        xb_dev = xb.to(device, non_blocking=True)
        yb_dev = yb.to(device, non_blocking=True)

        if use_amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits, _ = model(xb_dev)
        else:
            logits, _ = model(xb_dev)

        # Calcula cross-entropy em float32 para precisão exata
        loss_soma = F.cross_entropy(
            logits.float().flatten(0, 1),
            yb_dev.flatten(),
            reduction="sum",
        )
        soma_loss += loss_soma.item()
        soma_tokens += yb.numel()
        soma_bytes += int(bytes_por_token[yb].sum().item())

    if was_training:
        model.train()

    loss_media = soma_loss / max(1, soma_tokens)
    perplexidade = math.exp(min(loss_media, 20.0))
    bpb = soma_loss / (math.log(2.0) * max(1, soma_bytes))

    return {
        "loss": loss_media,
        "perplexity": perplexidade,
        "bpb": bpb,
        "tokens": soma_tokens,
        "bytes": soma_bytes,
    }


def salvar_checkpoint(
    caminho: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    passo: int,
    epoca: int,
    lote_na_epoca: int,
    model_config: dict,
    extra: dict | None = None,
    apenas_pesos: bool = False,
) -> None:
    """Salva checkpoint completo (para retomar treino) ou só os pesos (checkpoint final leve)."""
    caminho = Path(caminho)
    caminho.parent.mkdir(parents=True, exist_ok=True)
    modelo_real = desembrulhar_modelo(model)

    pacote = {
        "model": modelo_real.state_dict(),
        "model_config": model_config,
        "passo": passo,
        "epoca": epoca,
        "lote_na_epoca": lote_na_epoca,
        "extra": extra or {},
    }
    if not apenas_pesos and optimizer is not None:
        pacote["optimizer"] = optimizer.state_dict()
        if scaler is not None:
            pacote["scaler"] = scaler.state_dict()

    # Salva em arquivo temporário e renomeia: evita corromper checkpoint se o Colab cair no meio
    tmp = caminho.with_suffix(caminho.suffix + ".tmp")
    torch.save(pacote, tmp)
    tmp.replace(caminho)


def carregar_checkpoint(
    caminho: Path,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    device: torch.device | str = "cpu",
) -> dict:
    """Carrega pesos do modelo (e otimizador/scaler, se existirem) de um checkpoint."""
    ck = torch.load(caminho, map_location=device, weights_only=False)
    modelo_real = desembrulhar_modelo(model)
    modelo_real.load_state_dict(ck["model"])

    if optimizer is not None and "optimizer" in ck:
        optimizer.load_state_dict(ck["optimizer"])
    if scaler is not None and "scaler" in ck:
        scaler.load_state_dict(ck["scaler"])
    return ck


def sha256_arquivo(caminho: Path) -> str:
    """Calcula o hash SHA-256 de um arquivo (exigido no README para congelar checkpoints)."""
    h = hashlib.sha256()
    with Path(caminho).open("rb") as f:
        for bloco in iter(lambda: f.read(1024 * 1024), b""):
            h.update(bloco)
    return h.hexdigest()
