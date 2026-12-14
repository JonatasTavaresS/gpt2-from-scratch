"""Script oficial de avaliação exigido no enunciado: recebe um arquivo de texto e devolve o BPB.

Uso (funciona para qualquer um dos 4 modelos — a configuração vem salva dentro do checkpoint):
    python evaluate.py --checkpoint artifacts/vanilla_final.pt --text-file corpus_ufcg_introducoes_alunos/val.txt
    python evaluate.py --checkpoint artifacts/moe_active_final.pt --text-file caminho/para/test.txt
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from src.config import DOC_SEPARATOR, get_device_info
from src.data import locate_corpus
from src.dataset import criar_dataloader
from src.model import GPTModel
from src.tokenizer import TokenizadorUFCG, load_reference_tokenizer
from src.train_utils import avaliar_modelo, sha256_arquivo


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calcula Bits por Byte (BPB) de um checkpoint sobre um arquivo de texto."
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Caminho do checkpoint .pt (ex.: artifacts/vanilla_final.pt).",
    )
    parser.add_argument(
        "--text-file",
        type=str,
        required=True,
        help="Caminho do arquivo de texto para avaliar (ex.: val.txt ou test.txt).",
    )
    parser.add_argument(
        "--tokenizer",
        type=str,
        default=None,
        help="Caminho direto para tokenizer.json (opcional; se omitido, busca no corpus).",
    )
    parser.add_argument("--data-dir", type=str, default=None, help="Pasta do corpus (opcional).")
    parser.add_argument("--batch-size", type=int, default=64, help="Tamanho do lote na avaliação.")
    parser.add_argument("--out-json", type=str, default=None, help="Opcional: salva o resultado em JSON.")
    return parser.parse_args()


def tokenizar_arquivo_texto(text_path: Path, tokenizer: TokenizadorUFCG) -> np.ndarray:
    """Tokeniza um arquivo .txt seguindo exatamente o padrão do corpus (documentos separados por <|endoftext|>)."""
    conteudo = text_path.read_text(encoding="utf-8")

    if DOC_SEPARATOR in conteudo:
        docs = [d for d in conteudo.split(DOC_SEPARATOR) if d.strip()]
    else:
        docs = [conteudo]

    pedacos = []
    lote_tam = 1000
    for i in range(0, len(docs), lote_tam):
        for ids in tokenizer.encode_batch(docs[i : i + lote_tam]):
            pedacos.append(np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16))

    return np.concatenate(pedacos)


def main() -> None:
    args = parse_args()
    ckpt_path = Path(args.checkpoint)
    text_path = Path(args.text_file)

    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint não encontrado: {ckpt_path}")
    if not text_path.exists():
        raise FileNotFoundError(f"Arquivo de texto não encontrado: {text_path}")

    device_info = get_device_info()
    device = torch.device(device_info["device"])

    # Carrega tokenizador
    if args.tokenizer:
        tokenizer = TokenizadorUFCG(args.tokenizer)
    else:
        data_dir = locate_corpus(args.data_dir, download_if_missing=False)
        tokenizer = load_reference_tokenizer(data_dir)

    # Calcula SHA-256 do checkpoint (o professor confere esse hash na avaliação oral!)
    ckpt_hash = sha256_arquivo(ckpt_path)

    # Reconstrói o modelo exatamente a partir da configuração gravada no checkpoint
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model_cfg = ck["model_config"]
    model = GPTModel(model_cfg).to(device)
    model.load_state_dict(ck["model"])
    model.eval()

    # Tokeniza o arquivo de entrada e avalia em janelas sem sobreposição (igual à seção 9 do notebook)
    token_ids = tokenizar_arquivo_texto(text_path, tokenizer)
    context_length = model_cfg["context_length"]
    loader = criar_dataloader(
        token_ids,
        batch_size=args.batch_size,
        max_length=context_length,
        stride=context_length,
        shuffle=False,
        drop_last=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    bytes_por_token = torch.tensor(tokenizer.bytes_per_token(), dtype=torch.long)
    metrics = avaliar_modelo(
        model,
        loader,
        bytes_por_token=bytes_por_token,
        device=device,
        use_amp=(device.type == "cuda"),
    )

    resultado = {
        "checkpoint": str(ckpt_path),
        "checkpoint_sha256": ckpt_hash,
        "model_name": model_cfg.get("model_name", "desconhecido"),
        "text_file": str(text_path),
        "loss": round(metrics["loss"], 6),
        "perplexity": round(metrics["perplexity"], 4),
        "bpb": round(metrics["bpb"], 6),
        "tokens_evaluated": metrics["tokens"],
        "bytes_evaluated": metrics["bytes"],
    }

    print(f"Checkpoint : {ckpt_path} (modelo: {resultado['model_name']})")
    print(f"SHA-256    : {ckpt_hash}")
    print(f"Texto      : {text_path}")
    print(f"Tokens     : {metrics['tokens']:,} | Bytes UTF-8: {metrics['bytes']:,}")
    print(f"Loss       : {metrics['loss']:.4f}")
    print(f"Perplexity : {metrics['perplexity']:.2f}")
    print(f"BPB        : {metrics['bpb']:.4f}")

    if args.out_json:
        out_path = Path(args.out_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(resultado, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Salvo em   : {out_path}")


if __name__ == "__main__":
    main()
