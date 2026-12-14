"""Valida o ambiente, localiza o corpus e inspeciona o tokenizador BPE 16k de referência.

Equivale às seções 1, 2 e 3 do notebook inicial da disciplina, em formato reproduzível
por um único comando:

    python -m scripts.check_tokenizer
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.config import DEFAULT_SEED, FIXED_PROMPTS, get_device_info, set_seed
from src.data import locate_corpus, resolve_work_dir
from src.tokenizer import (
    inspect_segmentation,
    load_reference_tokenizer,
    measure_fertility,
)

DEFAULT_EXAMPLES = [
    "Este trabalho tem como objetivo analisá-lo à luz da literatura.",
    "É preciso dá-lo como referência acadêmica (SILVA, 2023) e desenvolvê-lo.",
    *FIXED_PROMPTS,
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verifica setup, corpus e tokenizador BPE 16k de referência."
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Caminho explícito para a pasta do corpus (opcional).",
    )
    parser.add_argument(
        "--work-dir",
        type=str,
        default=None,
        help="Diretório para salvar artefatos/checkpoints (opcional).",
    )
    parser.add_argument(
        "--sample-chars",
        type=int,
        default=200_000,
        help="Número de caracteres lidos de val.txt para medir fertilidade (padrão: 200000).",
    )
    parser.add_argument(
        "--full-val",
        action="store_true",
        help="Mede fertilidade em todo o arquivo val.txt em vez de uma amostra.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Não tenta baixar o corpus do Google Drive caso não seja encontrado localmente.",
    )
    parser.add_argument(
        "--log-out",
        type=str,
        default="logs/tokenizer_check.json",
        help="Arquivo JSON para registrar os resultados da verificação.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(DEFAULT_SEED)

    # 1. Ambiente
    device_info = get_device_info()
    print(
        f"[1/3] Ambiente: device={device_info['device']} "
        f"({device_info['name']}) | torch={device_info['torch_version']} | seed={DEFAULT_SEED}"
    )

    # 2. Corpus e diretório de saída
    data_dir = locate_corpus(
        data_dir=args.data_dir,
        download_if_missing=not args.no_download,
    )
    work_dir = resolve_work_dir(args.work_dir)
    arquivos = sorted(p.name for p in data_dir.iterdir())
    print(f"[2/3] Corpus localizado em: {data_dir}")
    print(f"      Conteúdo: {arquivos}")
    print(f"      Diretório de saída (WORK_DIR): {work_dir}")

    # 3. Tokenizador de referência (16k)
    tokenizer = load_reference_tokenizer(data_dir)
    print(
        f"[3/3] Tokenizador carregado: vocab={tokenizer.n_vocab} | "
        f"id('<|endoftext|>')={tokenizer.eot_id}"
    )

    # Conferência básica do token especial <|endoftext|>
    eot_check = tokenizer.encode("<|endoftext|>", allowed_special={"<|endoftext|>"})
    assert eot_check == [tokenizer.eot_id], f"Esperado [{tokenizer.eot_id}], obtido {eot_check}"

    # Inspeção qualitativa (round-trip e segmentação)
    print("\n--- Exemplos de segmentação ---")
    exemplos = inspect_segmentation(tokenizer, DEFAULT_EXAMPLES)
    for item in exemplos:
        assert item["roundtrip_exato"], f"Falha no round-trip para: {item['texto']!r}"
        print(f"Texto ({item['n_tokens']} tokens): {item['texto']}")
        print(f"  Tokens: {item['tokens']}")

    # Fertilidade na validação
    val_path = data_dir / "val.txt"
    with val_path.open("r", encoding="utf-8") as f:
        amostra = f.read() if args.full_val else f.read(args.sample_chars)

    stats_val = measure_fertility(tokenizer, amostra)
    escopo = "val.txt completo" if args.full_val else f"amostra de {args.sample_chars:,} chars de val.txt"
    print(
        f"\n--- Fertilidade ({escopo}) ---\n"
        f"Palavras: {stats_val['n_palavras']:,} | Tokens: {stats_val['n_tokens']:,} | "
        f"Bytes: {stats_val['n_bytes']:,}\n"
        f"Fertilidade: {stats_val['tokens_por_palavra']:.4f} tokens/palavra | "
        f"Média: {stats_val['bytes_por_token']:.4f} bytes/token"
    )

    # Salvar log versionável
    log_path = Path(args.log_out)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seed": DEFAULT_SEED,
        "device": device_info,
        "vocab_size": tokenizer.n_vocab,
        "eot_id": tokenizer.eot_id,
        "val_fertility_scope": escopo,
        "val_fertility": stats_val,
        "examples": exemplos,
    }
    log_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nLog salvo em: {log_path}")


if __name__ == "__main__":
    main()
