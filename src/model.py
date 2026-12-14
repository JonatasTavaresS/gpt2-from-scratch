"""Arquitetura GPT-2 (vanilla, MoE e RMSNorm+SwiGLU) em código simples e legível.

Este arquivo reúne todos os blocos do modelo em um único lugar para facilitar a leitura
e a explicação durante a avaliação oral:
  1. Normalização: LayerNorm (GPT-2) e RMSNorm (estilo Llama).
  2. Camada densa (FFN): FeedForward com GELU (GPT-2), SwiGLU (Llama) e MoELayer (MoE).
  3. Atenção: MultiHeadAttention (com opção FlashAttention ou cálculo manual).
  4. Bloco Transformer e modelo completo GPTModel.
"""

from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# 1. Camadas de normalização
# ---------------------------------------------------------------------------

class LayerNorm(nn.Module):
    """Normalização padrão do GPT-2: centraliza na média 0 e variância 1."""

    def __init__(self, emb_dim: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.eps = eps
        # Dois vetores treináveis: um multiplica (scale) e outro soma (shift)
        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        media = x.mean(dim=-1, keepdim=True)
        variancia = x.var(dim=-1, keepdim=True, unbiased=False)
        x_norm = (x - media) / torch.sqrt(variancia + self.eps)
        return self.scale * x_norm + self.shift


class RMSNorm(nn.Module):
    """Normalização usada no Llama: divide só pela raiz da média quadrática (sem média/shift).

    Mais simples e um pouco mais rápida que LayerNorm, com metade dos parâmetros.
    """

    def __init__(self, emb_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Calcula em float32 para não perder precisão quando usamos fp16
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms * self.scale.float()).to(x.dtype)


def criar_norm(norm_type: str, emb_dim: int) -> nn.Module:
    if norm_type == "layernorm":
        return LayerNorm(emb_dim)
    if norm_type == "rmsnorm":
        return RMSNorm(emb_dim)
    raise ValueError(f"norm_type inválido: {norm_type}")


# ---------------------------------------------------------------------------
# 2. Camadas Feed-Forward (FFN padrão, SwiGLU e Mixture of Experts)
# ---------------------------------------------------------------------------

class FeedForward(nn.Module):
    """FFN padrão do GPT-2: expande a dimensão, aplica GELU e volta ao tamanho original."""

    def __init__(self, emb_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.fc1 = nn.Linear(emb_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


class SwiGLU(nn.Module):
    """FFN estilo Llama (Shazeer, 2020): usa uma porta (gate) multiplicativa com SiLU.

    Tem 3 projeções lineares (sem bias):
      saida = w_out( SiLU(w_gate(x)) * w_val(x) )
    Por ter 3 matrizes em vez de 2, usamos hidden_dim ≈ 2/3 do FFN padrão para manter
    o mesmo número de parâmetros do vanilla.
    """

    def __init__(self, emb_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.w_val = nn.Linear(emb_dim, hidden_dim, bias=False)
        self.w_out = nn.Linear(hidden_dim, emb_dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(F.silu(self.w_gate(x)) * self.w_val(x))


class MoELayer(nn.Module):
    """Camada Mixture of Experts (MoE) com roteamento top-k e loss de balanceamento.

    Em vez de 1 FFN grande para todos os tokens, temos `num_experts` FFNs menores.
    Um roteador linear olha cada token e escolhe apenas os `top_k` melhores especialistas.
    A loss auxiliar (estilo Switch Transformer) incentiva o roteador a dividir os tokens
    de forma equilibrada entre todos os especialistas, evitando o "colapso" (quando o
    modelo passa a usar só 1 ou 2 especialistas e ignora o resto).
    """

    def __init__(self, emb_dim: int, hidden_dim: int, num_experts: int = 8, top_k: int = 2) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        # Roteador: transforma cada token em uma nota (logit) para cada especialista
        self.router = nn.Linear(emb_dim, num_experts, bias=False)
        # Lista com os N especialistas (cada um é um FFN igual ao do GPT-2)
        self.experts = nn.ModuleList(
            [FeedForward(emb_dim, hidden_dim) for _ in range(num_experts)]
        )
        # Guardamos estatísticas do último passo para logs e análise de especialização
        self.last_expert_counts: torch.Tensor | None = None
        self.last_topk_indices: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, seq_len, emb_dim = x.shape
        # Achata para [total_tokens, emb_dim] para rotear token por token
        x_flat = x.reshape(-1, emb_dim)
        total_tokens = x_flat.shape[0]

        # 1. Roteador calcula a probabilidade de cada especialista para cada token (em float32 para estabilidade)
        router_logits = self.router(x_flat).float()            # [T, E]
        router_probs = F.softmax(router_logits, dim=-1)        # [T, E]

        # 2. Escolhe os top_k especialistas com maior probabilidade por token
        topk_probs, topk_idx = torch.topk(router_probs, k=self.top_k, dim=-1)  # [T, K]
        # Renormaliza os pesos escolhidos para somarem 1
        topk_weights = topk_probs / (topk_probs.sum(dim=-1, keepdim=True) + 1e-9)

        # 3. Loss auxiliar de balanceamento de carga (Switch Transformer):
        #    f_i = fração de escolhas que foram para o especialista i
        #    P_i = probabilidade média que o roteador deu ao especialista i
        #    aux_loss = E * sum(f_i * P_i) -> mínimo (= 1.0) quando todos têm uso igual (1/E)
        one_hot = F.one_hot(topk_idx, num_classes=self.num_experts).float()  # [T, K, E]
        counts = one_hot.sum(dim=(0, 1))                                     # [E]
        frac_tokens = counts / (total_tokens * self.top_k)                   # [E], soma = 1
        mean_probs = router_probs.mean(dim=0)                                # [E], soma = 1
        aux_loss = self.num_experts * torch.sum(frac_tokens * mean_probs)

        # Guarda contagens (fora do grafo de gradiente) para monitorar colapso
        self.last_expert_counts = counts.detach()
        self.last_topk_indices = topk_idx.detach().reshape(batch, seq_len, self.top_k)

        # 4. Passa cada grupo de tokens apenas pelos especialistas escolhidos
        out_flat = torch.zeros_like(x_flat)
        for expert_id, expert in enumerate(self.experts):
            # Descobre quais tokens escolheram este especialista em qualquer uma das k posições
            token_pos, slot_pos = torch.where(topk_idx == expert_id)
            if token_pos.numel() == 0:
                continue
            expert_in = x_flat[token_pos]                      # tokens roteados para cá
            expert_out = expert(expert_in)                     # saída do especialista
            peso = topk_weights[token_pos, slot_pos].unsqueeze(-1)
            # Garante o mesmo dtype (float32/float16) do acumulador out_flat sob autocast fp16
            contribuicao = (expert_out.float() * peso).to(out_flat.dtype)
            out_flat.index_add_(0, token_pos, contribuicao)

        return out_flat.reshape(batch, seq_len, emb_dim), aux_loss


# ---------------------------------------------------------------------------
# 3. Atenção Causal Multi-Cabeça (manual ou FlashAttention)
# ---------------------------------------------------------------------------

class MultiHeadAttention(nn.Module):
    """Atenção causal multi-cabeça.

    - Se `use_flash=True`: usa `F.scaled_dot_product_attention(..., is_causal=True)`,
      que ativa FlashAttention / núcleos otimizados do PyTorch (mais rápido e usa menos VRAM).
    - Se `use_flash=False`: faz o cálculo manual com máscara triangular (usado no
      benchmark de comparação "antes vs. depois das otimizações").
    """

    def __init__(
        self,
        d_in: int,
        d_out: int,
        context_length: int,
        dropout: float,
        num_heads: int,
        qkv_bias: bool = False,
        use_flash: bool = True,
    ) -> None:
        super().__init__()
        assert d_out % num_heads == 0, "d_out precisa ser divisível por num_heads"
        self.d_out = d_out
        self.num_heads = num_heads
        self.head_dim = d_out // num_heads
        self.dropout_p = dropout
        self.use_flash = use_flash

        self.W_query = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=qkv_bias)
        self.out_proj = nn.Linear(d_out, d_out)
        self.dropout = nn.Dropout(dropout)

        # Máscara triangular superior (impede um token de ver tokens futuros)
        mask = torch.triu(torch.ones(context_length, context_length, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, num_tokens, _ = x.shape

        # Projeta Q, K, V e separa em cabeças: [B, T, D] -> [B, H, T, head_dim]
        q = self.W_query(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.W_key(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.W_value(x).view(b, num_tokens, self.num_heads, self.head_dim).transpose(1, 2)

        if self.use_flash:
            # Caminho otimizado (FlashAttention / Memory-Efficient Attention do PyTorch)
            drop_p = self.dropout_p if self.training else 0.0
            context = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=True)
        else:
            # Caminho manual do livro (cap. 3): útil para medir o ganho do FlashAttention
            scores = (q @ k.transpose(2, 3)) / math.sqrt(self.head_dim)
            scores = scores.masked_fill(self.mask[:num_tokens, :num_tokens], float("-inf"))
            weights = F.softmax(scores, dim=-1)
            weights = self.dropout(weights)
            context = weights @ v

        # Junta as cabeças de volta: [B, H, T, head_dim] -> [B, T, D]
        context = context.transpose(1, 2).contiguous().view(b, num_tokens, self.d_out)
        return self.out_proj(context)


# ---------------------------------------------------------------------------
# 4. Bloco Transformer e Modelo GPT Completo
# ---------------------------------------------------------------------------

class TransformerBlock(nn.Module):
    """Um bloco Transformer: Atenção Causal + FFN (ou SwiGLU ou MoE) com conexões residuais."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        emb_dim = cfg["emb_dim"]
        self.ff_type = cfg.get("ff_type", "gelu")

        self.norm1 = criar_norm(cfg.get("norm_type", "layernorm"), emb_dim)
        self.att = MultiHeadAttention(
            d_in=emb_dim,
            d_out=emb_dim,
            context_length=cfg["context_length"],
            dropout=cfg["drop_rate"],
            num_heads=cfg["n_heads"],
            qkv_bias=cfg["qkv_bias"],
            use_flash=cfg.get("use_flash", True),
        )
        self.drop_shortcut = nn.Dropout(cfg["drop_rate"])
        self.norm2 = criar_norm(cfg.get("norm_type", "layernorm"), emb_dim)

        hidden_dim = cfg.get("ff_hidden_dim", 4 * emb_dim)
        if self.ff_type == "gelu":
            self.ff = FeedForward(emb_dim, hidden_dim)
        elif self.ff_type == "swiglu":
            self.ff = SwiGLU(emb_dim, hidden_dim)
        elif self.ff_type == "moe":
            self.ff = MoELayer(
                emb_dim=emb_dim,
                hidden_dim=hidden_dim,
                num_experts=cfg["num_experts"],
                top_k=cfg["top_k"],
            )
        else:
            raise ValueError(f"ff_type inválido: {self.ff_type}")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Subcamada 1: comunicação entre tokens (atenção) + conexão residual
        x = x + self.drop_shortcut(self.att(self.norm1(x)))

        # Subcamada 2: processamento individual (FFN, SwiGLU ou MoE) + conexão residual
        h = self.norm2(x)
        if self.ff_type == "moe":
            ff_out, aux_loss = self.ff(h)
        else:
            ff_out = self.ff(h)
            aux_loss = x.new_zeros(())

        x = x + self.drop_shortcut(ff_out)
        return x, aux_loss


class GPTModel(nn.Module):
    """Modelo decoder-only estilo GPT-2 configurável para os 4 experimentos da atividade."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = dict(cfg)
        emb_dim = cfg["emb_dim"]

        self.tok_emb = nn.Embedding(cfg["vocab_size"], emb_dim)
        self.pos_emb = nn.Embedding(cfg["context_length"], emb_dim)
        self.drop_emb = nn.Dropout(cfg["drop_rate"])

        self.trf_blocks = nn.ModuleList(
            [TransformerBlock(cfg) for _ in range(cfg["n_layers"])]
        )
        self.final_norm = criar_norm(cfg.get("norm_type", "layernorm"), emb_dim)
        self.out_head = nn.Linear(emb_dim, cfg["vocab_size"], bias=False)

    def forward(self, in_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Recebe IDs [B, T] e retorna (logits [B, T, vocab], aux_loss_media)."""
        _, seq_len = in_idx.shape
        tok_embeds = self.tok_emb(in_idx)
        pos_embeds = self.pos_emb(torch.arange(seq_len, device=in_idx.device))
        x = self.drop_emb(tok_embeds + pos_embeds)

        total_aux_loss = x.new_zeros(())
        for block in self.trf_blocks:
            x, aux_loss = block(x)
            total_aux_loss = total_aux_loss + aux_loss

        # Média da loss auxiliar entre as camadas (para modelos densos é sempre 0)
        mean_aux_loss = total_aux_loss / len(self.trf_blocks)

        x = self.final_norm(x)
        logits = self.out_head(x)
        return logits, mean_aux_loss

    def count_parameters(self) -> dict[str, int]:
        """Retorna total de parâmetros e quantos são ativos por token (importante no MoE)."""
        total = sum(p.numel() for p in self.parameters())
        inativos = 0
        for block in self.trf_blocks:
            if isinstance(block.ff, MoELayer):
                # Cada especialista tem o mesmo tamanho; (N - top_k) ficam inativos por token
                params_por_expert = sum(p.numel() for p in block.ff.experts[0].parameters())
                inativos += (block.ff.num_experts - block.ff.top_k) * params_por_expert
        return {
            "total": total,
            "active_per_token": total - inativos,
        }

    def get_moe_counts(self) -> list[list[float]]:
        """Retorna a contagem de tokens por especialista em cada camada MoE no último passo."""
        counts = []
        for block in self.trf_blocks:
            if isinstance(block.ff, MoELayer) and block.ff.last_expert_counts is not None:
                counts.append(block.ff.last_expert_counts.cpu().tolist())
        return counts


@torch.no_grad()
def gerar_texto(
    model: GPTModel,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 60,
    temperature: float = 0.8,
    top_k: int = 40,
    device: torch.device | str = "cpu",
) -> str:
    """Gera texto a partir de um prompt (usado para salvar amostras dos 3 prompts fixos)."""
    was_training = model.training
    model.eval()

    ids = tokenizer.encode(prompt)
    idx = torch.tensor([ids], dtype=torch.long, device=device)
    context_length = model.cfg["context_length"]

    for _ in range(max_new_tokens):
        idx_cond = idx[:, -context_length:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]  # pega só as notas do último token

        if temperature <= 0:
            next_id = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            if top_k is not None and top_k > 0:
                valores, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < valores[:, [-1]]] = float("-inf")
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        idx = torch.cat([idx, next_id], dim=1)

    if was_training:
        model.train()
    return tokenizer.decode(idx[0].tolist())
