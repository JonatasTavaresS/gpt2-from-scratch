"""Analisa quais tipos de token e quais áreas/centros da UFCG cada especialista MoE recebe.

Atende diretamente à exigência do item 2 da Trilha Pós-graduação:
  - Verifica se há colapso ou uso equilibrado dos especialistas;
  - Mede que tipos de token vão para cada especialista (palavras funcionais, números,
    citações no formato (AUTOR, ano), pontuação e palavras de conteúdo);
  - Usa a coluna `sigla_centro` do `val.parquet` para verificar se há especialização
    por centro ou por grande área (Engenharias, Saúde, Direito, Humanidades, Agrárias).

Exemplo de uso:
    python -m scripts.analyze_moe --checkpoint artifacts/moe_active_final.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import re

import pyarrow.parquet as pq
import torch

from src.config import get_device_info
from src.data import locate_corpus
from src.model import GPTModel, MoELayer
from src.tokenizer import load_reference_tokenizer

# Palavras funcionais mais comuns em português (artigos, preposições, conjunções, pronomes)
PALAVRAS_FUNCIONAIS = {
    "a", "o", "as", "os", "um", "uma", "uns", "umas",
    "de", "da", "do", "das", "dos", "em", "no", "na", "nos", "nas",
    "por", "pelo", "pela", "pelos", "pelas", "para", "com", "sem", "sob", "sobre", "entre",
    "ao", "aos", "à", "às", "até", "após", "ante", "contra", "desde",
    "e", "ou", "mas", "porém", "contudo", "todavia", "pois", "porque", "como", "se", "que",
    "é", "são", "foi", "foram", "ser", "está", "estão", "tem", "têm", "há",
    "este", "esta", "estes", "estas", "isto", "esse", "essa", "esses", "essas", "isso",
    "seu", "sua", "seus", "suas", "nosso", "nossa", "não", "mais", "também", "já", "muito",
}

# Agrupamento simples dos 11 centros da UFCG em grandes áreas do conhecimento
CENTRO_PARA_AREA = {
    "CEEI": "Engenharias/Exatas",
    "CTRN": "Engenharias/Exatas",
    "CCT": "Engenharias/Exatas",
    "CCBS": "Saude",
    "CES": "Saude",
    "CSTR": "Saude",
    "CCJS": "Direito/Sociais",
    "CH": "Humanidades",
    "CFP": "Humanidades",
    "CCTA": "Agrarias/Semiarido",
    "CDSA": "Agrarias/Semiarido",
}

# Padrão simples de citações acadêmicas brasileiras, ex.: (SILVA, 2020), (SOUZA et al., 2019)
REGEX_CITACAO = re.compile(r"\([A-ZÁÉÍÓÚÂÊÔÃÕÇ][A-Za-zÁÉÍÓÚÂÊÔÃÕÇáéíóúâêôãõç\s.,;&\-]{1,60}?\d{4}[a-z]?\)")
REGEX_PONTUACAO = re.compile(r"^[\W_]+$", re.UNICODE)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analisa especialização de experts em um modelo MoE.")
    parser.add_argument("--checkpoint", type=str, required=True, help="Caminho do checkpoint MoE (.pt).")
    parser.add_argument("--data-dir", type=str, default=None, help="Pasta do corpus (opcional).")
    parser.add_argument("--max-docs", type=int, default=300, help="Máximo de documentos do val.parquet analisados.")
    parser.add_argument("--logs-dir", type=str, default="logs", help="Onde salvar os CSVs e JSON.")
    return parser.parse_args()


def classificar_tokens_do_texto(texto: str, tokenizer) -> tuple[list[int], list[str]]:
    """Tokeniza um texto e atribui uma categoria simples para cada token."""
    encoding = tokenizer.tok.encode(texto)
    ids = encoding.ids
    offsets = encoding.offsets  # (inicio_char, fim_char) de cada token no texto original

    # Marca quais posições de caractere estão dentro de uma citação (AUTOR, ano)
    em_citacao = [False] * (len(texto) + 1)
    for match in REGEX_CITACAO.finditer(texto):
        for pos in range(match.start(), match.end()):
            em_citacao[pos] = True

    categorias = []
    for token_id, (ini, fim) in zip(ids, offsets):
        if ini < fim and ini < len(em_citacao) and em_citacao[ini]:
            categorias.append("citacao")
            continue

        peca = tokenizer.decode([token_id]).strip()
        if not peca or REGEX_PONTUACAO.match(peca):
            categorias.append("pontuacao")
        elif any(ch.isdigit() for ch in peca):
            categorias.append("numeros")
        elif peca.lower() in PALAVRAS_FUNCIONAIS:
            categorias.append("palavras_funcionais")
        else:
            categorias.append("conteudo")

    return ids, categorias


def entropia_normalizada(contagens: list[float]) -> float:
    """Mede quão equilibrado está o uso dos especialistas (1.0 = perfeito, 0.0 = colapso total)."""
    total = sum(contagens)
    n = len(contagens)
    if total <= 0 or n <= 1:
        return 0.0
    ent = 0.0
    for c in contagens:
        if c > 0:
            p = c / total
            ent -= p * math.log(p)
    return ent / math.log(n)


def _salvar_tabela(caminho: Path, linhas: list[dict]) -> None:
    if not linhas:
        return
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        writer.writeheader()
        writer.writerows(linhas)


@torch.no_grad()
def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    device = torch.device(get_device_info()["device"])

    data_dir = locate_corpus(args.data_dir, download_if_missing=False)
    tokenizer = load_reference_tokenizer(data_dir)

    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg = ck["model_config"]
    if cfg.get("ff_type") != "moe":
        raise ValueError(f"O checkpoint '{ckpt_path}' não é de um modelo MoE (ff_type={cfg.get('ff_type')}).")

    model = GPTModel(cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    model_name = cfg.get("model_name", ckpt_path.stem)
    num_layers = cfg["n_layers"]
    num_experts = cfg["num_experts"]
    context_length = cfg["context_length"]

    # Lê textos e centros do val.parquet
    tabela = pq.read_table(data_dir / "val.parquet", columns=["texto", "sigla_centro"])
    textos = tabela["texto"].to_pylist()
    centros = tabela["sigla_centro"].to_pylist()

    if args.max_docs and args.max_docs < len(textos):
        textos = textos[: args.max_docs]
        centros = centros[: args.max_docs]

    # Contadores: camada -> grupo -> vetor [num_experts]
    por_tipo: list[dict[str, list[int]]] = [{} for _ in range(num_layers)]
    por_centro: list[dict[str, list[int]]] = [{} for _ in range(num_layers)]
    por_area: list[dict[str, list[int]]] = [{} for _ in range(num_layers)]
    total_por_camada = [[0] * num_experts for _ in range(num_layers)]

    def somar(dicionario: dict[str, list[int]], chave: str, expert_id: int) -> None:
        if chave not in dicionario:
            dicionario[chave] = [0] * num_experts
        dicionario[chave][expert_id] += 1

    print(f"Analisando MoE '{model_name}' em {len(textos)} documentos do val.parquet...")

    for texto, centro in zip(textos, centros):
        if not texto:
            continue
        centro = centro or "DESCONHECIDO"
        area = CENTRO_PARA_AREA.get(centro, "Outros")

        ids, categorias = classificar_tokens_do_texto(texto, tokenizer)
        # Limita a 2 janelas por documento para manter a análise rápida e equilibrada entre documentos
        ids = ids[: context_length * 2]
        categorias = categorias[: context_length * 2]

        for inicio in range(0, len(ids), context_length):
            janela_ids = ids[inicio : inicio + context_length]
            janela_cats = categorias[inicio : inicio + context_length]
            if len(janela_ids) < 8:
                continue

            xb = torch.tensor([janela_ids], dtype=torch.long, device=device)
            model(xb)

            for layer_idx, block in enumerate(model.trf_blocks):
                if not isinstance(block.ff, MoELayer) or block.ff.last_topk_indices is None:
                    continue
                # last_topk_indices tem shape [1, seq_len, top_k]
                escolhas = block.ff.last_topk_indices[0].cpu().tolist()
                for cat, experts_escolhidos in zip(janela_cats, escolhas):
                    for exp_id in experts_escolhidos:
                        total_por_camada[layer_idx][exp_id] += 1
                        somar(por_tipo[layer_idx], cat, exp_id)
                        somar(por_centro[layer_idx], centro, exp_id)
                        somar(por_area[layer_idx], area, exp_id)

    def formatar_linhas(estrutura: list[dict[str, list[int]]], nome_coluna: str) -> list[dict]:
        linhas = []
        for layer_idx, grupos in enumerate(estrutura):
            for chave in sorted(grupos.keys()):
                vetor = grupos[chave]
                soma = max(1, sum(vetor))
                row = {"layer": layer_idx, nome_coluna: chave, "total_assignments": sum(vetor)}
                for exp_id, c in enumerate(vetor):
                    row[f"expert_{exp_id}_pct"] = round(100.0 * c / soma, 2)
                linhas.append(row)
        return linhas

    logs_dir = Path(args.logs_dir)
    linhas_tipo = formatar_linhas(por_tipo, "token_type")
    linhas_centro = formatar_linhas(por_centro, "sigla_centro")
    linhas_area = formatar_linhas(por_area, "area")

    _salvar_tabela(logs_dir / f"{model_name}_moe_by_token_type.csv", linhas_tipo)
    _salvar_tabela(logs_dir / f"{model_name}_moe_by_center.csv", linhas_centro)
    _salvar_tabela(logs_dir / f"{model_name}_moe_by_area.csv", linhas_area)

    resumo_camadas = []
    for layer_idx, counts in enumerate(total_por_camada):
        soma = max(1, sum(counts))
        pcts = [round(100.0 * c / soma, 2) for c in counts]
        resumo_camadas.append(
            {
                "layer": layer_idx,
                "expert_pct": pcts,
                "normalized_entropy": round(entropia_normalizada(counts), 4),
                "min_pct": min(pcts),
                "max_pct": max(pcts),
            }
        )

    resumo = {
        "model_name": model_name,
        "checkpoint": str(ckpt_path),
        "docs_analyzed": len(textos),
        "layer_balance": resumo_camadas,
    }
    json_path = logs_dir / f"{model_name}_moe_analysis.json"
    json_path.write_text(json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n--- Balanceamento geral por camada (ideal uniforme = 12.5% cada, entropia = 1.0) ---")
    for item in resumo_camadas:
        print(
            f"Camada {item['layer']}: entropia={item['normalized_entropy']:.3f} | "
            f"min={item['min_pct']:.1f}% max={item['max_pct']:.1f}% | pct={item['expert_pct']}"
        )
    print(f"\nCSVs e resumo salvos em: {logs_dir}/{model_name}_moe_*.csv e {json_path}")


if __name__ == "__main__":
    main()
