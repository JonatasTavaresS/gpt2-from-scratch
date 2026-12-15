# Atividade 1 — GPT-2 do zero em português (Trilha Pós-graduação)

Repositório da Atividade 1 (*GPT-2 do zero em português: modificações e comparação com o vanilla*), baseado em *Build a Large Language Model (From Scratch)* (Sebastian Raschka) e treinado no corpus de introduções de trabalhos acadêmicos da UFCG.

## Visão geral dos 4 experimentos

Todos os modelos usam o mesmo tokenizador BPE de 16k de referência, mesma semente (`123`), mesmo orçamento (**1 época = 27.443.200 tokens**, 1.675 passos com `batch_size=64` e `context_length=256`) e mesmo pipeline otimizado na GPU **Tesla T4** (`fp16` + `GradScaler`, FlashAttention, `AdamW(fused=True)` e `torch.compile`):

| Experimento | Comando | Arquitetura | Parâmetros Totais | Ativos / token |
|---|---|---|---:|---:|
| **Treino 1** | `python -m scripts.train --model vanilla` | GPT-2 Vanilla (LayerNorm + GELU) | 11.414.016 | 11.414.016 |
| **Treino 2** | `python -m scripts.train --model moe_active` | MoE (8 experts, top-2, largura 512) | 17.733.120 | 11.423.232 |
| **Treino 3** | `python -m scripts.train --model moe_total` | MoE (8 experts, top-2, largura 128) | 11.429.376 | 9.847.296 |
| **Treino 4** | `python -m scripts.train --model llama_style` | RMSNorm + SwiGLU (largura 688) | 11.422.976 | 11.422.976 |

## Resultados principais (GPU Tesla T4)

### Benchmark de otimizações (200 passos — `logs/benchmark_optimizations.csv`)

| Cenário | Tokens/s | VRAM Pico (MB) | Speedup |
|---|---:|---:|---:|
| 1. Baseline (`fp32`, atenção manual, AdamW comum) | 57.393,7 | 6.106,2 | 1,00× |
| 2. + `fp16` + `GradScaler` | 114.646,4 | 4.600,2 | 2,00× |
| 3. + FlashAttention (`scaled_dot_product_attention`) | 138.055,2 | 4.153,2 | 2,41× |
| 4. + `AdamW(fused=True)` | 143.247,6 | 4.153,2 | 2,50× |
| 5. + `torch.compile` | **200.590,8** | **3.801,5** | **3,49×** |

### Comparação dos 4 modelos (1 época — `logs/*_summary.json`)

| Modelo | Val Loss | Val PPL | Val BPB | Tokens/s | VRAM Pico (MB) | Tempo (s) |
|---|---:|---:|---:|---:|---:|---:|
| **MoE (mesmos ativos)** | **4,9338** | **138,91** | **1,4228** | 93.149,2 | 4.230,5 | 294,6 |
| **RMSNorm + SwiGLU** | 4,9831 | 145,93 | 1,4370 | 118.621,0 | 3.853,9 | 231,4 |
| **Vanilla otimizado** | 5,0274 | 152,53 | 1,4498 | **132.238,5** | **3.801,6** | **207,5** |
| **MoE (mesmos totais)** | 5,1264 | 168,41 | 1,4783 | 100.524,9 | 3.959,3 | 273,0 |

## Hashes SHA-256 dos checkpoints finais

> Checkpoints finais congelados disponíveis para download em: https://drive.google.com/drive/folders/14QA8Zl5H2xPZppQIf5mobCzNehjuAY4D?usp=sharing  
> Todos os arquivos abaixo correspondem exatamente aos pesos avaliados e prontos para validação no conjunto de teste via `evaluate.py`.

| Modelo | Arquivo | SHA-256 | BPB (val) | BPB (teste) |
|---|---|---|---:|---:|
| Vanilla otimizado | `vanilla_final.pt` | `94b3bda6cbae2bc12f48f81325d1c6a5f38cd01f8b002d447583fdc0732a0ad2` | 1,4498 | *após liberação do teste* |
| MoE (mesmos ativos) | `moe_active_final.pt` | `17eda35dd9cac6bd2a47bf1eafb064f89cff1df032d321965469d53b2bba9f5c` | 1,4228 | *após liberação do teste* |
| MoE (mesmos totais) | `moe_total_final.pt` | `a9f4b8f6f87d2c1badc28df1b9f60faa740938e2d8834309a45489f618a63886` | 1,4783 | *após liberação do teste* |
| RMSNorm + SwiGLU | `llama_style_final.pt` | `abf177e37c38ca52efb01d6a8fda920255f4b71c3bf92fe48b9f01f9bfaa4cc5` | 1,4370 | *após liberação do teste* |

## Estrutura do repositório

```text
.
├── evaluate.py                                # Script oficial de avaliação (recebe texto e devolve BPB + SHA-256)
├── src/
│   ├── config.py                              # Configurações dos 4 modelos, seed e hiperparâmetros fixos
│   ├── data.py                                # Localização automática do corpus (Local, Colab, Kaggle)
│   ├── tokenizer.py                           # Wrapper do tokenizador 16k de referência + bytes por token
│   ├── dataset.py                             # Pré-tokenização (.npy uint16), Dataset sob demanda e DataLoaders
│   ├── model.py                               # LayerNorm, RMSNorm, FFN, SwiGLU, MoE, Atenção e GPTModel
│   └── train_utils.py                         # Otimizador, schedule de LR, BPB, checkpoints e SHA-256
├── scripts/
│   ├── check_tokenizer.py                     # Valida ambiente, corpus e tokenizador 16k
│   ├── benchmark_optimizations.py             # Mede tokens/s e VRAM antes e depois das 4 otimizações
│   ├── train.py                               # Treina qualquer um dos 4 modelos (com checkpoint e --resume)
│   ├── analyze_moe.py                         # Analisa colapso e especialização por token e sigla_centro
│   └── plot_results.py                        # Gera gráficos em figures/ a partir dos logs
├── notebooks/
│   ├── 01_setup_e_tokenizador.ipynb           # Notebook curto só até o tokenizador
│   └── rodar_experimentos_colab_kaggle.ipynb  # Notebook completo para rodar tudo na GPU T4 (Colab/Kaggle)
├── tests/
│   └── test_pipeline.py                       # Testes unitários (shapes, parâmetros, máscara causal, MoE, checkpoint)
├── logs/                                      # Logs versionados (CSV/JSON) de todos os experimentos
├── figures/                                   # Gráficos gerados a partir dos logs
└── requirements.txt
```

## Reprodução com um comando por experimento

### 0. Instalar dependências
```bash
pip install -r requirements.txt
```

### 1. Testes unitários e validação do tokenizador (16k)
```bash
python tests/test_pipeline.py
python -m scripts.check_tokenizer
```

### 2. Benchmark de otimizações (200 passos — antes vs. depois)
```bash
python -m scripts.benchmark_optimizations --steps 200
```

### 3. Treinar os 4 modelos (1 época cada; use `--resume` para retomar se a sessão cair)
```bash
python -m scripts.train --model vanilla --resume
python -m scripts.train --model moe_active --resume
python -m scripts.train --model moe_total --resume
python -m scripts.train --model llama_style --resume
```

### 4. Analisar utilização e especialização dos experts do MoE
```bash
python -m scripts.analyze_moe --checkpoint artifacts/moe_active_final.pt
python -m scripts.analyze_moe --checkpoint artifacts/moe_total_final.pt
```

### 5. Avaliar qualquer checkpoint em um arquivo de texto (`evaluate.py`)
```bash
python evaluate.py --checkpoint artifacts/vanilla_final.pt --text-file corpus_ufcg_introducoes_alunos/val.txt
```
Quando o conjunto de teste for liberado após o prazo, basta apontar `--text-file` para o `test.txt`.

### 6. Gerar gráficos dos experimentos
```bash
python -m scripts.plot_results
```
