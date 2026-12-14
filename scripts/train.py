"""Script único de treino para os 4 modelos da Pós-graduação.

Exemplos (um comando por experimento):
    python -m scripts.train --model vanilla
    python -m scripts.train --model moe_active
    python -m scripts.train --model moe_total
    python -m scripts.train --model llama_style

Recursos incluídos conforme o enunciado:
  - Orçamento fixo: 1 época (~27,4M tokens), mesma semente (123) e mesmo schedule de LR.
  - Pipeline otimizado na GPU T4: fp16 + GradScaler, FlashAttention, AdamW fused, torch.compile.
  - Avaliação na validação a cada 10% do treino (loss, perplexidade e BPB).
  - Checkpoint automático a cada N passos + retomada (--resume) caso a sessão caia.
  - Logs versionados em CSV e JSON + amostras geradas nos 3 prompts fixos + hash SHA-256.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import time

import torch
import torch.nn.functional as F

from src.config import (
    DEFAULT_SEED,
    FIXED_PROMPTS,
    MODEL_PRESETS,
    TRAIN_DEFAULTS,
    get_device_info,
    get_model_config,
    set_seed,
)
from src.data import locate_corpus, resolve_work_dir
from src.dataset import criar_dataloader, iterar_lotes_pulando, pre_tokenizar
from src.model import GPTModel, gerar_texto
from src.tokenizer import load_reference_tokenizer
from src.train_utils import (
    aplicar_lr,
    avaliar_modelo,
    calcular_lr,
    carregar_checkpoint,
    criar_otimizador,
    desembrulhar_modelo,
    salvar_checkpoint,
    sha256_arquivo,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Treina um dos 4 modelos da Atividade 1 (Pós).")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=list(MODEL_PRESETS.keys()),
        help="Qual modelo treinar: vanilla, moe_active, moe_total ou llama_style.",
    )
    parser.add_argument("--batch-size", type=int, default=TRAIN_DEFAULTS["batch_size"])
    parser.add_argument("--lr-max", type=float, default=TRAIN_DEFAULTS["lr_max"])
    parser.add_argument("--lr-min", type=float, default=TRAIN_DEFAULTS["lr_min"])
    parser.add_argument("--warmup-ratio", type=float, default=TRAIN_DEFAULTS["warmup_ratio"])
    parser.add_argument("--weight-decay", type=float, default=TRAIN_DEFAULTS["weight_decay"])
    parser.add_argument("--grad-clip", type=float, default=TRAIN_DEFAULTS["grad_clip"])
    parser.add_argument("--aux-loss-weight", type=float, default=TRAIN_DEFAULTS["aux_loss_weight"])
    parser.add_argument("--checkpoint-every", type=int, default=TRAIN_DEFAULTS["checkpoint_every"])
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--resume", action="store_true", help="Retoma do último checkpoint se existir.")
    parser.add_argument("--no-compile", action="store_true", help="Desliga torch.compile.")
    parser.add_argument("--no-amp", action="store_true", help="Desliga fp16 (usa fp32).")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Opcional: limita o número de passos (use apenas para testes rápidos).",
    )
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--work-dir", type=str, default=None)
    parser.add_argument("--logs-dir", type=str, default="logs")
    parser.add_argument("--no-download", action="store_true")
    return parser.parse_args()


def _escrever_csv(caminho: Path, linhas: list[dict]) -> None:
    if not linhas:
        return
    caminho.parent.mkdir(parents=True, exist_ok=True)
    with caminho.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(linhas[0].keys()))
        writer.writeheader()
        writer.writerows(linhas)


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device_info = get_device_info()
    device = torch.device(device_info["device"])
    use_amp = (device.type == "cuda") and (not args.no_amp)
    use_compile = (device.type == "cuda") and (not args.no_compile)

    data_dir = locate_corpus(args.data_dir, download_if_missing=not args.no_download)
    work_dir = resolve_work_dir(args.work_dir)
    logs_dir = Path(args.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    # 1. Tokenizador e dados pré-tokenizados
    tokenizer = load_reference_tokenizer(data_dir)
    bytes_por_token = torch.tensor(tokenizer.bytes_per_token(), dtype=torch.long)

    train_ids = pre_tokenizar(data_dir, work_dir, tokenizer, "train")
    val_ids = pre_tokenizar(data_dir, work_dir, tokenizer, "val")

    cfg = get_model_config(args.model, use_flash=True)
    context_length = cfg["context_length"]

    # stride = context_length garante que cada token é visto 1 vez por época (orçamento fixo)
    train_loader = criar_dataloader(
        train_ids,
        batch_size=args.batch_size,
        max_length=context_length,
        stride=context_length,
        shuffle=True,
        drop_last=True,
        num_workers=2 if device.type == "cuda" else 0,
        seed=args.seed,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = criar_dataloader(
        val_ids,
        batch_size=args.batch_size,
        max_length=context_length,
        stride=context_length,
        shuffle=False,
        drop_last=False,
        num_workers=2 if device.type == "cuda" else 0,
        seed=args.seed,
        pin_memory=(device.type == "cuda"),
    )

    total_passos = len(train_loader) if args.max_steps is None else min(args.max_steps, len(train_loader))
    warmup_passos = max(1, int(total_passos * args.warmup_ratio))
    tokens_por_passo = args.batch_size * context_length
    orcamento_tokens = total_passos * tokens_por_passo

    # 2. Cria o modelo, otimizador e scaler
    model_raw = GPTModel(cfg).to(device)
    param_counts = model_raw.count_parameters()
    is_moe = cfg["ff_type"] == "moe"

    print(f"=== Treino: {args.model} ===")
    print(f"Dispositivo: {device} ({device_info['name']}) | fp16={use_amp} | compile={use_compile}")
    print(
        f"Parâmetros: {param_counts['total']:,} totais | "
        f"{param_counts['active_per_token']:,} ativos/token"
    )
    print(
        f"Orçamento: {total_passos:,} passos x {tokens_por_passo:,} tokens/passo = "
        f"{orcamento_tokens:,} tokens | warmup={warmup_passos} passos"
    )

    optimizer = criar_otimizador(
        model_raw,
        lr=args.lr_max,
        weight_decay=args.weight_decay,
        use_fused=(device.type == "cuda"),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    # 3. Retomada opcional de checkpoint (caso o Colab/Kaggle tenha caído)
    ckpt_resume_path = work_dir / f"{args.model}_resume.pt"
    ckpt_final_path = work_dir / f"{args.model}_final.pt"

    passo_inicial = 0
    tempo_acumulado_s = 0.0
    historico_passos: list[dict] = []
    historico_eval: list[dict] = []
    historico_moe: list[dict] = []

    if args.resume and ckpt_resume_path.exists():
        ck = carregar_checkpoint(ckpt_resume_path, model_raw, optimizer, scaler, device=device)
        passo_inicial = int(ck["passo"])
        extra = ck.get("extra", {})
        tempo_acumulado_s = float(extra.get("tempo_acumulado_s", 0.0))
        historico_passos = list(extra.get("historico_passos", []))
        historico_eval = list(extra.get("historico_eval", []))
        historico_moe = list(extra.get("historico_moe", []))
        print(f"Checkpoint retomado de {ckpt_resume_path} no passo {passo_inicial}/{total_passos}.")

    # Aplica torch.compile depois de carregar o checkpoint
    model: torch.nn.Module = model_raw
    if use_compile:
        try:
            # No MoE existem cortes dinâmicos por especialista; torch.compile ainda funciona
            # em modo padrão (com graph breaks automáticos), mas tratamos erro por segurança.
            model = torch.compile(model_raw)
            print("torch.compile ativado.")
        except Exception as exc:
            print(f"[aviso] torch.compile não pôde ser ativado ({exc}); seguindo sem compilação.")
            use_compile = False

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # Define em quais passos vamos avaliar na validação (a cada 10% do treino + final)
    eval_steps = {
        max(1, round(total_passos * k / TRAIN_DEFAULTS["eval_points"]))
        for k in range(1, TRAIN_DEFAULTS["eval_points"] + 1)
    }
    eval_steps.add(total_passos)

    # Avaliação inicial antes do passo 1 (apenas se estivermos começando do zero)
    if passo_inicial == 0:
        val_init = avaliar_modelo(model, val_loader, bytes_por_token, device, use_amp=use_amp)
        historico_eval.append(
            {
                "step": 0,
                "tokens_seen": 0,
                "train_loss_recent": round(val_init["loss"], 4),
                "val_loss": round(val_init["loss"], 4),
                "val_perplexity": round(val_init["perplexity"], 2),
                "val_bpb": round(val_init["bpb"], 4),
                "elapsed_s": 0.0,
            }
        )
        print(
            f"[Step 0/{total_passos}] Val loss={val_init['loss']:.4f} | "
            f"PPL={val_init['perplexity']:.2f} | BPB={val_init['bpb']:.4f}"
        )

    # 4. Loop principal de treino (1 época)
    model.train()
    t_sessao = time.time()
    loss_janela = []
    aux_janela = []
    # Acumulador de uso dos especialistas entre avaliações (só usado no MoE)
    moe_counts_acc: list[torch.Tensor] | None = None

    lotes = iterar_lotes_pulando(train_loader, pular=passo_inicial)
    for passo in range(passo_inicial + 1, total_passos + 1):
        try:
            xb, yb = next(lotes)
        except StopIteration:
            break

        lr_atual = calcular_lr(
            passo=passo - 1,
            total_passos=total_passos,
            lr_max=args.lr_max,
            lr_min=args.lr_min,
            warmup_passos=warmup_passos,
        )
        aplicar_lr(optimizer, lr_atual)

        xb = xb.to(device, non_blocking=True)
        yb = yb.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)

        if use_amp:
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits, aux_loss = model(xb)
                ce_loss = F.cross_entropy(logits.flatten(0, 1), yb.flatten())
                loss_total = ce_loss + args.aux_loss_weight * aux_loss if is_moe else ce_loss
            scaler.scale(loss_total).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            logits, aux_loss = model(xb)
            ce_loss = F.cross_entropy(logits.flatten(0, 1), yb.flatten())
            loss_total = ce_loss + args.aux_loss_weight * aux_loss if is_moe else ce_loss
            loss_total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()

        ce_val = float(ce_loss.item())
        aux_val = float(aux_loss.item())
        loss_janela.append(ce_val)
        aux_janela.append(aux_val)

        # Soma contagens de uso dos especialistas para monitorar balanceamento ao longo do treino
        if is_moe:
            contagens = desembrulhar_modelo(model).get_moe_counts()
            if contagens:
                if moe_counts_acc is None:
                    moe_counts_acc = [torch.tensor(c, dtype=torch.float64) for c in contagens]
                else:
                    for idx_camada, c in enumerate(contagens):
                        moe_counts_acc[idx_camada] += torch.tensor(c, dtype=torch.float64)

        # Log leve a cada 25 passos (ou no último passo)
        if passo % 25 == 0 or passo == total_passos:
            tempo_total_agora = tempo_acumulado_s + (time.time() - t_sessao)
            tokens_vistos = passo * tokens_por_passo
            tps_medio = tokens_vistos / max(tempo_total_agora, 1e-9)
            historico_passos.append(
                {
                    "step": passo,
                    "tokens_seen": tokens_vistos,
                    "lr": round(lr_atual, 7),
                    "train_loss": round(sum(loss_janela) / len(loss_janela), 4),
                    "aux_loss": round(sum(aux_janela) / len(aux_janela), 4),
                    "tokens_per_sec": round(tps_medio, 1),
                    "elapsed_s": round(tempo_total_agora, 2),
                }
            )

        # Avaliação na validação a cada 10% do treino
        if passo in eval_steps:
            tempo_total_agora = tempo_acumulado_s + (time.time() - t_sessao)
            val_metrics = avaliar_modelo(model, val_loader, bytes_por_token, device, use_amp=use_amp)
            media_train = sum(loss_janela) / max(1, len(loss_janela))
            historico_eval.append(
                {
                    "step": passo,
                    "tokens_seen": passo * tokens_por_passo,
                    "train_loss_recent": round(media_train, 4),
                    "val_loss": round(val_metrics["loss"], 4),
                    "val_perplexity": round(val_metrics["perplexity"], 2),
                    "val_bpb": round(val_metrics["bpb"], 4),
                    "elapsed_s": round(tempo_total_agora, 2),
                }
            )
            print(
                f"[Step {passo}/{total_passos}] Train loss={media_train:.4f} | "
                f"Val loss={val_metrics['loss']:.4f} | PPL={val_metrics['perplexity']:.2f} | "
                f"BPB={val_metrics['bpb']:.4f} | {tempo_total_agora:.1f}s"
            )
            loss_janela.clear()
            aux_janela.clear()

            # Registra fração de uso de cada especialista neste trecho do treino
            if is_moe and moe_counts_acc is not None:
                for layer_idx, vec in enumerate(moe_counts_acc):
                    fracs = (vec / max(vec.sum().item(), 1.0)).tolist()
                    row = {"step": passo, "layer": layer_idx}
                    for exp_id, frac in enumerate(fracs):
                        row[f"expert_{exp_id}"] = round(frac, 4)
                    historico_moe.append(row)
                moe_counts_acc = None

        # Checkpoint periódico de segurança para retomada
        if args.checkpoint_every > 0 and passo % args.checkpoint_every == 0 and passo < total_passos:
            tempo_total_agora = tempo_acumulado_s + (time.time() - t_sessao)
            salvar_checkpoint(
                caminho=ckpt_resume_path,
                model=model,
                optimizer=optimizer,
                scaler=scaler,
                passo=passo,
                epoca=1,
                lote_na_epoca=passo,
                model_config=cfg,
                extra={
                    "tempo_acumulado_s": tempo_total_agora,
                    "historico_passos": historico_passos,
                    "historico_eval": historico_eval,
                    "historico_moe": historico_moe,
                },
                apenas_pesos=False,
            )
            print(f"  -> Checkpoint de retomada salvo em {ckpt_resume_path} (passo {passo})")

    # 5. Finalização: métricas finais, amostras nos 3 prompts fixos, checkpoint final e SHA-256
    if device.type == "cuda":
        torch.cuda.synchronize()
    tempo_parede_total_s = tempo_acumulado_s + (time.time() - t_sessao)
    peak_mem_mb = (
        torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        if device.type == "cuda"
        else 0.0
    )
    throughput_tps = orcamento_tokens / max(tempo_parede_total_s, 1e-9)

    modelo_limpo = desembrulhar_modelo(model)
    amostras = {}
    set_seed(args.seed)
    for prompt in FIXED_PROMPTS:
        amostras[prompt] = gerar_texto(
            modelo_limpo,
            tokenizer,
            prompt=prompt,
            max_new_tokens=60,
            temperature=0.8,
            top_k=40,
            device=device,
        )

    final_eval = historico_eval[-1]
    salvar_checkpoint(
        caminho=ckpt_final_path,
        model=model,
        optimizer=None,
        scaler=None,
        passo=total_passos,
        epoca=1,
        lote_na_epoca=total_passos,
        model_config=cfg,
        extra={"final_val": final_eval},
        apenas_pesos=True,
    )
    hash_final = sha256_arquivo(ckpt_final_path)

    # Salva todos os logs versionáveis
    _escrever_csv(logs_dir / f"{args.model}_train_steps.csv", historico_passos)
    _escrever_csv(logs_dir / f"{args.model}_eval.csv", historico_eval)
    if is_moe:
        _escrever_csv(logs_dir / f"{args.model}_moe_usage.csv", historico_moe)

    resumo = {
        "model": args.model,
        "seed": args.seed,
        "device": device_info,
        "use_amp_fp16": use_amp,
        "use_compile": use_compile,
        "model_config": cfg,
        "params_total": param_counts["total"],
        "params_active_per_token": param_counts["active_per_token"],
        "steps": total_passos,
        "tokens_trained": orcamento_tokens,
        "wall_time_s": round(tempo_parede_total_s, 2),
        "throughput_tokens_per_sec": round(throughput_tps, 1),
        "peak_memory_mb": round(peak_mem_mb, 1),
        "final_val_loss": final_eval["val_loss"],
        "final_val_perplexity": final_eval["val_perplexity"],
        "final_val_bpb": final_eval["val_bpb"],
        "checkpoint_final": str(ckpt_final_path),
        "checkpoint_sha256": hash_final,
        "generated_samples": amostras,
    }
    resumo_path = logs_dir / f"{args.model}_summary.json"
    resumo_path.write_text(json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print("\n=== Treino concluído ===")
    print(f"Modelo: {args.model}")
    print(
        f"Val final: loss={final_eval['val_loss']:.4f} | "
        f"PPL={final_eval['val_perplexity']:.2f} | BPB={final_eval['val_bpb']:.4f}"
    )
    print(
        f"Desempenho: {throughput_tps:,.1f} tokens/s | "
        f"VRAM pico={peak_mem_mb:.1f} MB | Tempo={tempo_parede_total_s:.1f}s"
    )
    print(f"Checkpoint final: {ckpt_final_path}")
    print(f"SHA-256: {hash_final}")
    print(f"Resumo salvo em: {resumo_path}")
    print("\n--- Amostras geradas (prompts fixos) ---")
    for prompt, texto in amostras.items():
        print(f"> {prompt}\n  {texto}\n")


if __name__ == "__main__":
    main()
