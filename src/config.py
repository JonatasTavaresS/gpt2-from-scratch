"""Configurações dos 4 experimentos da Atividade 1 (Pós-graduação) e utilitários simples."""

from __future__ import annotations

import copy
import os
import random

# Semente fixa para todos os treinos (garante comparação justa entre modelos)
DEFAULT_SEED = 123

# ID do arquivo corpus_ufcg_introducoes_alunos.zip no Google Drive do professor
DEFAULT_DRIVE_ID = "1bwMhXvZK0QXUrbeXQLq3cmyGuQGfZ2Ch"

# Separador entre introduções nos arquivos train.txt e val.txt
DOC_SEPARATOR = "\n<|endoftext|>\n"

# 3 prompts fixos pedidos no enunciado para comparar amostras geradas
FIXED_PROMPTS = [
    "Nos últimos anos,",
    "Este trabalho tem como objetivo",
    "No contexto brasileiro,",
]

# Configuração base reduzida (~11,4M parâmetros) — igual à tabela do enunciado
GPT_CONFIG_BASE = {
    "vocab_size": 16000,     # tamanho do vocabulário do tokenizador de referência
    "context_length": 256,   # quantos tokens o modelo lê por vez
    "emb_dim": 256,          # tamanho do vetor de cada token
    "n_heads": 4,            # cabeças de atenção por bloco
    "n_layers": 4,           # número de blocos Transformer empilhados
    "drop_rate": 0.1,        # dropout para evitar overfitting
    "qkv_bias": False,       # sem bias nas projeções Q, K, V (como no livro)
    "ff_hidden_dim": 1024,   # largura interna do FFN padrão (4 * emb_dim)
    "norm_type": "layernorm",  # "layernorm" ou "rmsnorm"
    "ff_type": "gelu",         # "gelu", "swiglu" ou "moe"
    "num_experts": 0,          # usado apenas quando ff_type == "moe"
    "top_k": 0,                # quantos especialistas cada token ativa no MoE
    "use_flash": True,         # usa FlashAttention (scaled_dot_product_attention)
}

# Os 4 modelos obrigatórios da trilha de Pós-graduação
MODEL_PRESETS = {
    # Treino 1: GPT-2 padrão do livro com atenção rápida (FlashAttention)
    "vanilla": {
        **GPT_CONFIG_BASE,
        "model_name": "vanilla",
        "norm_type": "layernorm",
        "ff_type": "gelu",
    },
    # Treino 2: MoE com os MESMOS parâmetros ativos por token que o vanilla
    # (2 especialistas ativos * largura 512 = 1024, igual ao FFN vanilla; 8 no total)
    "moe_active": {
        **GPT_CONFIG_BASE,
        "model_name": "moe_active",
        "norm_type": "layernorm",
        "ff_type": "moe",
        "num_experts": 8,
        "top_k": 2,
        "ff_hidden_dim": 512,
    },
    # Treino 3: MoE com os MESMOS parâmetros totais que o vanilla
    # (8 especialistas * largura 128 = 1024, mesmo total do vanilla; só 2 ativos por token)
    "moe_total": {
        **GPT_CONFIG_BASE,
        "model_name": "moe_total",
        "norm_type": "layernorm",
        "ff_type": "moe",
        "num_experts": 8,
        "top_k": 2,
        "ff_hidden_dim": 128,
    },
    # Treino 4: Modificação à escolha — RMSNorm + SwiGLU (estilo Llama)
    # SwiGLU tem 3 matrizes em vez de 2, então usamos ~2/3 de 1024 (688, múltiplo de 16)
    # para manter praticamente o mesmo número de parâmetros do vanilla (~11,4M).
    "llama_style": {
        **GPT_CONFIG_BASE,
        "model_name": "llama_style",
        "norm_type": "rmsnorm",
        "ff_type": "swiglu",
        "ff_hidden_dim": 688,
    },
}

# Hiperparâmetros fixos de treino (mesmos para os 4 modelos -> comparação justa)
TRAIN_DEFAULTS = {
    "batch_size": 64,         # 64 * 256 = 16.384 tokens por passo (~1.675 passos = 1 época)
    "lr_max": 6e-4,           # taxa de aprendizado máxima após o warmup
    "lr_min": 6e-5,           # taxa mínima no final do decaimento cosseno (10% do máximo)
    "warmup_ratio": 0.05,     # 5% iniciais dos passos usados para aquecimento (warmup)
    "weight_decay": 0.1,      # regularização aplicada apenas às matrizes de peso
    "grad_clip": 1.0,         # limite da norma do gradiente (evita explosão)
    "aux_loss_weight": 0.01,  # peso da loss auxiliar de balanceamento de carga no MoE
    "checkpoint_every": 500,  # salva checkpoint de segurança a cada 500 passos
    "eval_points": 10,        # avalia na validação a cada 10% do treino (como pede o PDF)
}


def get_model_config(name: str, use_flash: bool = True) -> dict:
    """Devolve uma cópia da configuração de um dos 4 modelos."""
    if name not in MODEL_PRESETS:
        opcoes = ", ".join(MODEL_PRESETS.keys())
        raise ValueError(f"Modelo desconhecido: '{name}'. Escolha entre: {opcoes}")
    cfg = copy.deepcopy(MODEL_PRESETS[name])
    cfg["use_flash"] = use_flash
    return cfg


def set_seed(seed: int = DEFAULT_SEED) -> None:
    """Fixa a semente aleatória para que o experimento seja reprodutível."""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_device_info() -> dict[str, str]:
    """Retorna se vamos rodar em GPU (cuda) ou CPU e o nome do hardware."""
    try:
        import torch

        if torch.cuda.is_available():
            return {
                "device": "cuda",
                "name": torch.cuda.get_device_name(0),
                "torch_version": torch.__version__,
            }
        return {
            "device": "cpu",
            "name": "sem GPU",
            "torch_version": torch.__version__,
        }
    except ImportError:
        return {
            "device": "cpu",
            "name": "torch não instalado",
            "torch_version": "n/a",
        }
