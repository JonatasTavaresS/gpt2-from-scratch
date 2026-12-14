"""Benchmark curto (ex.: 200 passos) de tokens/s e memória de pico antes e depois das otimizações.

Exigido no item 1 da Trilha Pós-graduação:
  - Baseline sem otimizações: fp32 + atenção manual + AdamW comum + sem compile
  - + fp16 (precisão mista com GradScaler)
  - + FlashAttention (scaled_dot_product_attention)
  - + AdamW fused
  - + torch.compile (pipeline completo usado nos 4 treinos)

Exemplo de uso:
    python -m scripts.benchmark_optimizations --steps 200
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from src.config import DEFAULT_SEED, TRAIN_DEFAULTS, get_device_info, get_model_config, set_seed
from src.data import locate_corpus, resolve_work_dir
from src.dataset import criar_dataloader, pre_tokenizar
from src.model import GPTModel
from src.tokenizer import load_reference_tokenizer
from src.train_utils import criar_otimizador


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Mede tokens/s e VRAM antes e depois das otimizações.")
    parser.add_argument("--steps", type=int, default=200, help="Passos medidos em cada cenário (padrão: 200).")
    parser.add_argument("--warmup-steps", type=int, default=10, help="Passos de aquecimento antes de cronometrar.")
    parser.add_argument("--batch-size", type=int, default=TRAIN_DEFAULTS["batch_size"], help="Tamanho do lote.")
    parser.add_argument("--data-dir", type=str, default=None, help="Pasta do corpus (opcional).")
    parser.add_argument("--work-dir", type=str, default=None, help="Pasta de cache/artefatos (opcional).")
    parser.add_argument("--no-download", action="store_true", help="Não baixa o corpus automaticamente.")
    parser.add_argument("--out-dir", type=str, default="logs", help="Onde salvar CSV e JSON do benchmark.")
    return parser.parse_args()


def rodar_cenario(
    nome: str,
    train_loader,
    device: torch.device,
    steps: int,
    warmup_steps: int,
    use_amp: bool,
    use_flash: bool,
    use_fused: bool,
    use_compile: bool,
) -> dict:
    """Executa um cenário isolado medindo throughput (tokens/s) e memória de pico na GPU."""
    set_seed(DEFAULT_SEED)
    cfg = get_model_config("vanilla", use_flash=use_flash)
    model = GPTModel(cfg).to(device)

    compile_time_s = 0.0
    if use_compile and device.type == "cuda":
        t_comp = time.time()
        try:
            model = torch.compile(model)
        except Exception as exc:
            print(f"  [aviso] torch.compile falhou ({exc}); seguindo sem compilação neste cenário.")
            use_compile = False
        compile_time_s = time.time() - t_comp

    optimizer = criar_otimizador(
        model,
        lr=TRAIN_DEFAULTS["lr_max"],
        weight_decay=TRAIN_DEFAULTS["weight_decay"],
        use_fused=use_fused,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and device.type == "cuda"))

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    model.train()
    it = iter(train_loader)

    def proximo_lote():
        nonlocal it
        try:
            return next(it)
        except StopIteration:
            it = iter(train_loader)
            return next(it)

    def um_passo(xb, yb):
        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp and device.type == "cuda":
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits, _ = model(xb)
                loss = F.cross_entropy(logits.flatten(0, 1), yb.flatten())
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_DEFAULTS["grad_clip"])
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, _ = model(xb)
            loss = F.cross_entropy(logits.flatten(0, 1), yb.flatten())
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), TRAIN_DEFAULTS["grad_clip"])
            optimizer.step()
        return loss.item()

    # Passos de aquecimento (também absorvem o tempo de compilação JIT do torch.compile)
    t_warm = time.time()
    for _ in range(warmup_steps):
        xb, yb = proximo_lote()
        um_passo(xb, yb)
    if device.type == "cuda":
        torch.cuda.synchronize()
    warmup_elapsed_s = time.time() - t_warm

    # Agora medimos os `steps` passos valendo
    tokens_medidos = 0
    ultima_loss = 0.0
    t0 = time.time()
    for _ in range(steps):
        xb, yb = proximo_lote()
        ultima_loss = um_passo(xb, yb)
        tokens_medidos += xb.numel()
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_s = time.time() - t0

    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )
    tokens_per_sec = tokens_medidos / max(elapsed_s, 1e-9)

    resultado = {
        "cenario": nome,
        "use_amp_fp16": use_amp,
        "use_flash": use_flash,
        "use_fused_adamw": use_fused,
        "use_compile": use_compile,
        "steps": steps,
        "warmup_steps": warmup_steps,
        "warmup_time_s": round(warmup_elapsed_s + compile_time_s, 2),
        "elapsed_s": round(elapsed_s, 3),
        "tokens_per_sec": round(tokens_per_sec, 1),
        "peak_memory_mb": round(peak_mem_mb, 1),
        "last_loss": round(ultima_loss, 4),
    }

    del model, optimizer, scaler
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return resultado


def main() -> None:
    args = parse_args()
    device_info = get_device_info()
    device = torch.device(device_info["device"])
    print(f"Benchmark de otimizações | device={device} ({device_info['name']}) | steps={args.steps}")

    data_dir = locate_corpus(args.data_dir, download_if_missing=not args.no_download)
    work_dir = resolve_work_dir(args.work_dir)
    tokenizer = load_reference_tokenizer(data_dir)
    train_ids = pre_tokenizar(data_dir, work_dir, tokenizer, "train")

    train_loader = criar_dataloader(
        train_ids,
        batch_size=args.batch_size,
        max_length=256,
        stride=256,
        shuffle=True,
        drop_last=True,
        num_workers=2 if device.type == "cuda" else 0,
        seed=DEFAULT_SEED,
        pin_memory=(device.type == "cuda"),
    )

    cenarios = [
        ("1_baseline_fp32", False, False, False, False),
        ("2_plus_fp16", True, False, False, False),
        ("3_plus_flash", True, True, False, False),
        ("4_plus_fused_adamw", True, True, True, False),
        ("5_all_with_compile", True, True, True, True),
    ]

    resultados = []
    for nome, use_amp, use_flash, use_fused, use_compile in cenarios:
        print(f"\nRodando cenário: {nome} ...")
        res = rodar_cenario(
            nome=nome,
            train_loader=train_loader,
            device=device,
            steps=args.steps,
            warmup_steps=args.warmup_steps,
            use_amp=use_amp,
            use_flash=use_flash,
            use_fused=use_fused,
            use_compile=use_compile,
        )
        resultados.append(res)
        print(
            f"  -> {res['tokens_per_sec']:,.1f} tokens/s | "
            f"VRAM pico: {res['peak_memory_mb']:.1f} MB | "
            f"tempo: {res['elapsed_s']:.2f}s (aquecimento/compilação: {res['warmup_time_s']:.2f}s)"
        )

    # Calcula speedup em relação ao baseline
    base_tps = resultados[0]["tokens_per_sec"]
    for res in resultados:
        res["speedup_vs_baseline"] = round(res["tokens_per_sec"] / max(base_tps, 1e-9), 2)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / "benchmark_optimizations.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(resultados[0].keys()))
        writer.writeheader()
        writer.writerows(resultados)

    json_path = out_dir / "benchmark_optimizations.json"
    json_path.write_text(
        json.dumps(
            {"device": device_info, "batch_size": args.batch_size, "results": resultados},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    print(f"\nResultados salvos em: {csv_path} e {json_path}")


if __name__ == "__main__":
    main()
