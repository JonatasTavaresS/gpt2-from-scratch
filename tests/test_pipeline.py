"""Testes simples de sanidade (shapes, máscara causal, parâmetros, MoE e checkpoint).

Rode com:
    python tests/test_pipeline.py
"""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import torch

# Garante que a raiz do projeto esteja no sys.path mesmo rodando `python tests/test_pipeline.py`
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODEL_PRESETS, get_model_config, set_seed
from src.model import GPTModel
from src.train_utils import carregar_checkpoint, criar_otimizador, salvar_checkpoint


def test_shapes_e_parametros() -> None:
    """Confere shapes de saída e contagem exata de parâmetros (totais e ativos) dos 4 modelos."""
    esperados = {
        "vanilla": (11_414_016, 11_414_016),
        "moe_active": (17_733_120, 11_423_232),
        "moe_total": (11_429_376, 9_847_296),
        "llama_style": (11_422_976, 11_422_976),
    }

    x = torch.randint(0, 16000, (2, 16))
    for nome in MODEL_PRESETS:
        cfg = get_model_config(nome, use_flash=True)
        model = GPTModel(cfg)
        model.eval()
        counts = model.count_parameters()
        assert (counts["total"], counts["active_per_token"]) == esperados[nome], (
            f"{nome}: esperado {esperados[nome]}, obtido {(counts['total'], counts['active_per_token'])}"
        )

        logits, aux_loss = model(x)
        assert logits.shape == (2, 16, 16000), f"Shape inválido em {nome}: {logits.shape}"
        if cfg["ff_type"] == "moe":
            assert aux_loss.item() >= 0.99, f"aux_loss inesperada em {nome}: {aux_loss.item()}"
        else:
            assert aux_loss.item() == 0.0
        print(f"[OK] {nome:12s} | total={counts['total']:,} | ativos={counts['active_per_token']:,}")


def test_mascara_causal_e_flash() -> None:
    """Garante que alterar tokens futuros NÃO muda as previsões anteriores (causalidade)."""
    set_seed(123)
    x1 = torch.randint(0, 16000, (2, 12))
    x2 = x1.clone()
    x2[:, 6:] = (x2[:, 6:] + 1) % 16000  # altera apenas da posição 6 em diante

    # Confere tanto FlashAttention quanto atenção manual, e compara se batem entre si
    cfg_flash = get_model_config("vanilla", use_flash=True)
    cfg_manual = get_model_config("vanilla", use_flash=False)
    m_flash = GPTModel(cfg_flash).eval()
    m_manual = GPTModel(cfg_manual).eval()
    m_manual.load_state_dict(m_flash.state_dict())

    with torch.no_grad():
        y1_f, _ = m_flash(x1)
        y2_f, _ = m_flash(x2)
        y1_m, _ = m_manual(x1)
        y2_m, _ = m_manual(x2)

    assert torch.allclose(y1_f[:, :6, :], y2_f[:, :6, :], atol=1e-5), "Vazamento futuro no FlashAttention!"
    assert torch.allclose(y1_m[:, :6, :], y2_m[:, :6, :], atol=1e-5), "Vazamento futuro na atenção manual!"
    assert torch.allclose(y1_f, y1_m, atol=1e-5), "FlashAttention divergiu da atenção manual!"
    print("[OK] Máscara causal validada (FlashAttention == atenção manual, sem vazamento futuro)")


def test_gradiente_moe_e_checkpoint() -> None:
    """Confere backward no MoE (roteador + experts) e salvar/recarregar checkpoint."""
    set_seed(123)
    cfg = get_model_config("moe_total", use_flash=True)
    model = GPTModel(cfg)
    opt = criar_otimizador(model, lr=1e-3, weight_decay=0.1, use_fused=False)

    x = torch.randint(0, 16000, (2, 16))
    y = torch.randint(0, 16000, (2, 16))
    logits, aux_loss = model(x)
    loss = torch.nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten()) + 0.01 * aux_loss
    loss.backward()

    # Confere que o roteador recebeu gradiente
    router_grad = model.trf_blocks[0].ff.router.weight.grad
    assert router_grad is not None and router_grad.abs().sum().item() > 0
    opt.step()

    # Simula precisão mista (autocast bfloat16 na CPU) em MoE e llama_style para garantir compatibilidade de dtype
    for nome in ("moe_active", "llama_style"):
        m_amp = GPTModel(get_model_config(nome, use_flash=True))
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            logits_amp, aux_amp = m_amp(x)
            (logits_amp.float().mean() + 0.01 * aux_amp).backward()

    # Salva e recarrega checkpoint em pasta temporária
    with tempfile.TemporaryDirectory() as tmp:
        ckpt = Path(tmp) / "teste.pt"
        salvar_checkpoint(ckpt, model, opt, None, passo=10, epoca=1, lote_na_epoca=10, model_config=cfg)
        model2 = GPTModel(cfg)
        opt2 = criar_otimizador(model2, lr=1e-3, weight_decay=0.1, use_fused=False)
        ck = carregar_checkpoint(ckpt, model2, opt2)
        assert ck["passo"] == 10
        model.eval()
        model2.eval()
        with torch.no_grad():
            assert torch.allclose(model(x)[0], model2(x)[0], atol=1e-6)
    print("[OK] Gradiente do MoE (roteador + experts) e salvar/carregar checkpoint validados")


if __name__ == "__main__":
    test_shapes_e_parametros()
    test_mascara_causal_e_flash()
    test_gradiente_moe_e_checkpoint()
    print("\nTodos os testes passaram com sucesso!")
