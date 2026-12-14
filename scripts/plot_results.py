"""Gera automaticamente os gráficos a partir dos arquivos em logs/.

Uso:
    python -m scripts.plot_results

Gera as figuras disponíveis em `figures/`:
  - fig1_benchmark_otimizacoes.png (tokens/s e VRAM antes vs. depois)
  - fig2_curvas_validacao.png      (loss e BPB de validação dos 4 modelos)
  - fig3_moe_utilizacao_treino.png (uso dos 8 especialistas ao longo do treino)
  - fig4_moe_especializacao.png    (mapas de calor por tipo de token e por área)
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROTULOS_MODELOS = {
    "vanilla": "Vanilla (otimizado)",
    "moe_active": "MoE (mesmos ativos)",
    "moe_total": "MoE (mesmos totais)",
    "llama_style": "RMSNorm + SwiGLU",
}


def ler_csv(caminho: Path) -> list[dict]:
    with caminho.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_benchmark(logs_dir: Path, fig_dir: Path) -> None:
    caminho = logs_dir / "benchmark_optimizations.csv"
    if not caminho.exists():
        print(f"[pulando] {caminho} não encontrado.")
        return

    linhas = ler_csv(caminho)
    nomes = [r["cenario"].replace("_", "\n") for r in linhas]
    tps = [float(r["tokens_per_sec"]) for r in linhas]
    vram = [float(r["peak_memory_mb"]) for r in linhas]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    ax1.bar(nomes, tps, color="#2b6cb0")
    ax1.set_title("Throughput de treino (tokens/s)")
    ax1.set_ylabel("Tokens / segundo")
    ax1.grid(axis="y", alpha=0.3)

    ax2.bar(nomes, vram, color="#c05621")
    ax2.set_title("Memória de pico na GPU (VRAM)")
    ax2.set_ylabel("MB")
    ax2.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    destino = fig_dir / "fig1_benchmark_otimizacoes.png"
    fig.savefig(destino, dpi=300)
    plt.close(fig)
    print(f"Figura gerada: {destino}")


def plot_curvas_validacao(logs_dir: Path, fig_dir: Path) -> None:
    encontrados = {}
    for nome in ROTULOS_MODELOS:
        caminho = logs_dir / f"{nome}_eval.csv"
        if caminho.exists():
            encontrados[nome] = ler_csv(caminho)

    if not encontrados:
        print("[pulando] Nenhum arquivo *_eval.csv encontrado em logs/.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.3))
    for nome, linhas in encontrados.items():
        tokens_m = [float(r["tokens_seen"]) / 1e6 for r in linhas]
        val_loss = [float(r["val_loss"]) for r in linhas]
        val_bpb = [float(r["val_bpb"]) for r in linhas]
        rotulo = ROTULOS_MODELOS[nome]

        ax1.plot(tokens_m, val_loss, marker="o", markersize=4, label=rotulo)
        ax2.plot(tokens_m, val_bpb, marker="o", markersize=4, label=rotulo)

    ax1.set_title("Loss de validação ao longo da época")
    ax1.set_xlabel("Tokens vistos (milhões)")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(alpha=0.3)
    ax1.legend()

    ax2.set_title("Bits por Byte (BPB) na validação")
    ax2.set_xlabel("Tokens vistos (milhões)")
    ax2.set_ylabel("BPB (menor é melhor)")
    ax2.grid(alpha=0.3)
    ax2.legend()

    fig.tight_layout()
    destino = fig_dir / "fig2_curvas_validacao.png"
    fig.savefig(destino, dpi=300)
    plt.close(fig)
    print(f"Figura gerada: {destino}")


def plot_moe_utilizacao(logs_dir: Path, fig_dir: Path) -> None:
    modelos_moe = [m for m in ("moe_active", "moe_total") if (logs_dir / f"{m}_moe_usage.csv").exists()]
    if not modelos_moe:
        print("[pulando] Nenhum *_moe_usage.csv encontrado.")
        return

    fig, axes = plt.subplots(1, len(modelos_moe), figsize=(5.8 * len(modelos_moe), 4.2), squeeze=False)
    for ax, nome in zip(axes[0], modelos_moe):
        linhas = ler_csv(logs_dir / f"{nome}_moe_usage.csv")
        # Usa a última camada (layer 3) para visualização limpa da evolução temporal
        camadas = sorted({int(r["layer"]) for r in linhas})
        camada_alvo = camadas[-1]
        sub = [r for r in linhas if int(r["layer"]) == camada_alvo]
        steps = [int(r["step"]) for r in sub]
        expert_cols = [c for c in sub[0].keys() if c.startswith("expert_")]

        for col in expert_cols:
            vals = [100.0 * float(r[col]) for r in sub]
            ax.plot(steps, vals, marker=".", label=col.replace("expert_", "E"))

        ax.axhline(100.0 / len(expert_cols), color="black", linestyle="--", linewidth=1, alpha=0.6)
        ax.set_title(f"{ROTULOS_MODELOS[nome]} — uso por especialista (camada {camada_alvo})")
        ax.set_xlabel("Passo de treino")
        ax.set_ylabel("% de atribuições")
        ax.grid(alpha=0.3)
        ax.legend(ncol=4, fontsize=8)

    fig.tight_layout()
    destino = fig_dir / "fig3_moe_utilizacao_treino.png"
    fig.savefig(destino, dpi=300)
    plt.close(fig)
    print(f"Figura gerada: {destino}")


def plot_moe_especializacao(logs_dir: Path, fig_dir: Path, model_name: str = "moe_active") -> None:
    p_tipo = logs_dir / f"{model_name}_moe_by_token_type.csv"
    p_area = logs_dir / f"{model_name}_moe_by_area.csv"
    if not (p_tipo.exists() and p_area.exists()):
        print(f"[pulando] Arquivos de análise MoE para '{model_name}' não encontrados.")
        return

    def montar_matriz(caminho: Path, col_grupo: str):
        linhas = ler_csv(caminho)
        camadas = sorted({int(r["layer"]) for r in linhas})
        camada_alvo = camadas[-1]
        sub = [r for r in linhas if int(r["layer"]) == camada_alvo]
        exp_cols = [c for c in sub[0].keys() if c.endswith("_pct")]
        grupos = [r[col_grupo] for r in sub]
        mat = np.array([[float(r[c]) for c in exp_cols] for r in sub])
        return mat, grupos, [f"E{i}" for i in range(len(exp_cols))], camada_alvo

    mat_t, grp_t, exps, camada = montar_matriz(p_tipo, "token_type")
    mat_a, grp_a, _, _ = montar_matriz(p_area, "area")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4))
    im1 = ax1.imshow(mat_t, aspect="auto", cmap="YlGnBu")
    ax1.set_xticks(range(len(exps)), exps)
    ax1.set_yticks(range(len(grp_t)), grp_t)
    ax1.set_title(f"{ROTULOS_MODELOS.get(model_name, model_name)} — por tipo de token (camada {camada})")
    fig.colorbar(im1, ax=ax1, label="%")

    im2 = ax2.imshow(mat_a, aspect="auto", cmap="YlOrRd")
    ax2.set_xticks(range(len(exps)), exps)
    ax2.set_yticks(range(len(grp_a)), grp_a)
    ax2.set_title(f"{ROTULOS_MODELOS.get(model_name, model_name)} — por área/centro (camada {camada})")
    fig.colorbar(im2, ax=ax2, label="%")

    fig.tight_layout()
    destino = fig_dir / f"fig4_moe_especializacao_{model_name}.png"
    fig.savefig(destino, dpi=300)
    plt.close(fig)
    print(f"Figura gerada: {destino}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Gera gráficos dos experimentos.")
    parser.add_argument("--logs-dir", type=str, default="logs")
    parser.add_argument("--fig-dir", type=str, default="figures")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    fig_dir = Path(args.fig_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_benchmark(logs_dir, fig_dir)
    plot_curvas_validacao(logs_dir, fig_dir)
    plot_moe_utilizacao(logs_dir, fig_dir)
    plot_moe_especializacao(logs_dir, fig_dir, "moe_active")
    plot_moe_especializacao(logs_dir, fig_dir, "moe_total")


if __name__ == "__main__":
    main()
