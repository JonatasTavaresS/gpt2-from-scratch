"""Localização do corpus e resolução de diretórios de saída (Local, Colab e Kaggle)."""

from __future__ import annotations

import glob
import os
import shutil
import subprocess
import zipfile
from pathlib import Path

from src.config import DEFAULT_DRIVE_ID


def locate_corpus(
    data_dir: str | os.PathLike[str] | None = None,
    drive_id: str | None = DEFAULT_DRIVE_ID,
    download_if_missing: bool = True,
) -> Path:
    """Localiza a pasta do corpus em ambiente local, Kaggle ou Google Colab.

    Ordem de busca:
      1. Caminho explícito em `data_dir` ou variável de ambiente `CORPUS_DIR`.
      2. Kaggle (`/kaggle/input/**/train.txt`).
      3. Pastas locais padrão (`corpus_ufcg_introducoes_alunos`, `corpus`, `/content/corpus`).
      4. Download automático via `gdown` usando `drive_id` (caso `download_if_missing=True`).
    """
    explicit = data_dir or os.environ.get("CORPUS_DIR")
    if explicit:
        path = Path(explicit)
        if (path / "train.txt").exists():
            return path.resolve()
        raise FileNotFoundError(f"train.txt não encontrado em: {path}")

    # Kaggle
    kaggle_matches = glob.glob("/kaggle/input/**/train.txt", recursive=True)
    if kaggle_matches:
        return Path(kaggle_matches[0]).parent.resolve()

    # Local ou já descompactado no Colab
    for candidate in ("corpus_ufcg_introducoes_alunos", "corpus", "/content/corpus"):
        candidate_path = Path(candidate)
        if (candidate_path / "train.txt").exists():
            return candidate_path.resolve()

    # Download automático (Colab ou máquina sem o corpus ainda)
    if download_if_missing and drive_id:
        zip_path = Path("corpus.zip")
        target_dir = Path("corpus")

        if zip_path.exists():
            zip_path.unlink()
        if target_dir.exists():
            shutil.rmtree(target_dir)

        print("Baixando corpus do Google Drive via gdown...")
        subprocess.run(
            ["gdown", "--id", drive_id, "-O", str(zip_path)],
            check=True,
        )

        print("Descompactando corpus em 'corpus/'...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)

        # Caso o zip contenha uma subpasta única (ex.: corpus_ufcg_introducoes_alunos/)
        if (target_dir / "train.txt").exists():
            return target_dir.resolve()
        nested = list(target_dir.glob("**/train.txt"))
        if nested:
            return nested[0].parent.resolve()

    raise FileNotFoundError(
        "Corpus não encontrado. Informe --data-dir, defina CORPUS_DIR ou "
        "coloque os arquivos em 'corpus_ufcg_introducoes_alunos/' ou 'corpus/'."
    )


def resolve_work_dir(work_dir: str | os.PathLike[str] | None = None) -> Path:
    """Resolve e cria o diretório onde checkpoints e artefatos intermediários serão salvos."""
    if work_dir:
        path = Path(work_dir)
    elif os.environ.get("WORK_DIR"):
        path = Path(os.environ["WORK_DIR"])
    elif Path("/content/drive/MyDrive").exists():
        path = Path("/content/drive/MyDrive/Atividade1_checkpoints")
    elif Path("/kaggle/working").exists():
        path = Path("/kaggle/working/artifacts")
    else:
        path = Path("artifacts")

    path.mkdir(parents=True, exist_ok=True)
    return path.resolve()
