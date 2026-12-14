"""Pré-tokenização do corpus, Dataset sob demanda e DataLoaders reprodutíveis."""

from __future__ import annotations

from itertools import islice
from pathlib import Path
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import DEFAULT_SEED, DOC_SEPARATOR
from src.tokenizer import TokenizadorUFCG


def pre_tokenizar(
    data_dir: Path,
    work_dir: Path,
    tokenizer: TokenizadorUFCG,
    nome: str,
    tamanho_lote: int = 1000,
) -> np.ndarray:
    """Converte train.txt ou val.txt em um array de IDs (uint16) e salva em disco.

    Fazemos isso uma única vez porque tokenizar 27 milhões de tokens toda vez que o
    Colab/Kaggle reinicia desperdiça tempo. Como o vocabulário tem 16.000 tokens,
    uint16 (que vai até 65.535) guarda tudo usando metade da memória de int32.
    """
    destino = Path(work_dir) / f"{nome}_ids.npy"
    if destino.exists():
        return np.load(destino)

    t0 = time.time()
    arquivo_txt = Path(data_dir) / f"{nome}.txt"
    with arquivo_txt.open("r", encoding="utf-8") as f:
        # Cada documento é separado por uma linha contendo apenas <|endoftext|>
        docs = [d for d in f.read().split(DOC_SEPARATOR) if d.strip()]

    pedacos = []
    for i in range(0, len(docs), tamanho_lote):
        lote_docs = docs[i : i + tamanho_lote]
        for ids in tokenizer.encode_batch(lote_docs):
            # Coloca o token de fim de texto no final de cada documento
            pedacos.append(np.asarray(ids + [tokenizer.eot_id], dtype=np.uint16))

    tokens = np.concatenate(pedacos)
    np.save(destino, tokens)
    print(f"Pré-tokenizado '{nome}': {len(tokens):,} tokens em {time.time() - t0:.1f}s -> {destino}")
    return tokens


class GPTDatasetTokens(Dataset):
    """Dataset que recorta janelas (entrada, alvo) sob demanda sem estourar a RAM.

    Para cada janela:
      - x (entrada): tokens [i ... i + context_length - 1]
      - y (alvo):    tokens [i + 1 ... i + context_length] (mesma janela deslocada 1 posição)
    """

    def __init__(self, token_ids: np.ndarray, max_length: int, stride: int) -> None:
        self.ids = torch.from_numpy(token_ids.astype(np.int64))
        self.max_length = max_length
        self.stride = stride
        self.n = len(range(0, len(token_ids) - max_length, stride))

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        i = idx * self.stride
        x = self.ids[i : i + self.max_length]
        y = self.ids[i + 1 : i + self.max_length + 1]
        return x, y


def criar_dataloader(
    token_ids: np.ndarray,
    batch_size: int = 64,
    max_length: int = 256,
    stride: int = 256,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 2,
    seed: int = DEFAULT_SEED,
    pin_memory: bool = False,
) -> DataLoader:
    """Cria um DataLoader com embaralhamento reprodutível (mesma ordem dada a seed)."""
    dataset = GPTDatasetTokens(token_ids, max_length=max_length, stride=stride)
    gerador = torch.Generator().manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        num_workers=num_workers,
        pin_memory=pin_memory,
        generator=gerador,
    )


def iterar_lotes_pulando(loader: DataLoader, pular: int = 0):
    """Retorna um iterador do DataLoader pulando os primeiros `pular` lotes já treinados.

    Usado na retomada de checkpoints: como a seed do embaralhamento é fixa, pular os
    lotes já vistos faz o treino continuar exatamente do ponto onde parou.
    """
    return islice(iter(loader), pular, None)
