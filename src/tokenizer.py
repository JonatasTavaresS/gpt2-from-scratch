"""Carregamento e interface do tokenizador BPE de 16k de referência da UFCG."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Sequence

from tokenizers import Tokenizer


class TokenizadorUFCG:
    """Envolve o tokenizador da Hugging Face com a interface do `tiktoken` usada no livro.

    Permite reutilizar diretamente os códigos de *Build a Large Language Model (From Scratch)*
    que chamam `tokenizer.encode(texto, allowed_special={...})` e `tokenizer.decode(ids)`.
    """

    def __init__(self, caminho: str | os.PathLike[str]) -> None:
        self.caminho = Path(caminho)
        if not self.caminho.exists():
            raise FileNotFoundError(f"Arquivo do tokenizador não encontrado: {self.caminho}")

        self.tok = Tokenizer.from_file(str(self.caminho))
        self.eot_id = self.tok.token_to_id("<|endoftext|>")
        if self.eot_id is None:
            raise ValueError("Token especial '<|endoftext|>' não encontrado no vocabulário.")
        self.n_vocab = self.tok.get_vocab_size()

    def encode(self, texto: str, allowed_special: set[str] | None = None) -> list[int]:
        """Codifica uma string em lista de IDs de tokens."""
        # <|endoftext|> já está registrado como token especial no tokenizer.json
        _ = allowed_special
        return self.tok.encode(texto).ids

    def encode_batch(self, textos: Sequence[str]) -> list[list[int]]:
        """Codifica uma lista de strings em lote (muito mais rápido em Rust)."""
        return [enc.ids for enc in self.tok.encode_batch(list(textos))]

    def decode(self, ids: Iterable[int]) -> str:
        """Decodifica uma sequência de IDs de volta para string, preservando tokens especiais."""
        return self.tok.decode(list(ids), skip_special_tokens=False)

    def decode_tokens(self, ids: Iterable[int]) -> list[str]:
        """Decodifica cada ID separadamente para inspecionar a segmentação."""
        return [self.decode([token_id]) for token_id in ids]

    def bytes_per_token(self) -> list[int]:
        """Retorna o número de bytes UTF-8 de cada token do vocabulário (usado no cálculo de BPB)."""
        lengths = [len(self.decode([i]).encode("utf-8")) for i in range(self.n_vocab)]
        # O separador <|endoftext|> conta como 1 byte (quebra de linha), conforme o notebook oficial
        lengths[self.eot_id] = 1
        return lengths


def load_reference_tokenizer(data_dir: str | os.PathLike[str]) -> TokenizadorUFCG:
    """Carrega o tokenizador BPE 16k de referência a partir da pasta do corpus."""
    tokenizer_path = Path(data_dir) / "tokenizer_16k" / "tokenizer.json"
    return TokenizadorUFCG(tokenizer_path)


def measure_fertility(tokenizer: TokenizadorUFCG, texto: str) -> dict[str, float | int]:
    """Calcula a fertilidade (média de tokens por palavra) em um texto."""
    n_palavras = len(texto.split())
    n_tokens = len(tokenizer.encode(texto))
    n_bytes = len(texto.encode("utf-8"))
    if n_palavras == 0:
        raise ValueError("O texto de entrada não contém palavras.")
    return {
        "n_palavras": n_palavras,
        "n_tokens": n_tokens,
        "n_bytes": n_bytes,
        "tokens_por_palavra": n_tokens / n_palavras,
        "bytes_por_token": n_bytes / n_tokens if n_tokens else 0.0,
    }


def inspect_segmentation(tokenizer: TokenizadorUFCG, textos: Sequence[str]) -> list[dict]:
    """Retorna os IDs, tokens segmentados e verificação de round-trip para uma lista de frases."""
    resultados = []
    for texto in textos:
        ids = tokenizer.encode(texto)
        pecas = tokenizer.decode_tokens(ids)
        reconstruido = tokenizer.decode(ids)
        resultados.append(
            {
                "texto": texto,
                "n_tokens": len(ids),
                "ids": ids,
                "tokens": pecas,
                "roundtrip_exato": reconstruido == texto,
            }
        )
    return resultados
