"""TrenetPlus mimari, KV-cache ve araç sandbox birim testleri."""
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import arac  # noqa: E402
from chat_calculator import ChatCalculator  # noqa: E402
from trenet import build_model  # noqa: E402


TINY_CFG = {
    "arch": "trenet_plus",
    "model": {
        "vocab_size": 256,
        "dim": 64,
        "n_layers": 2,
        "n_heads": 4,
        "ffn_hidden": 128,
        "kv_rank": 16,
        "qk_nope_dim": 8,
        "qk_rope_dim": 8,
        "v_dim": 16,
        "max_seq_len": 128,
        "val_residual": True,
        "embed_skip": True,
        "out_gate": True,
        "short_conv": 4,
        "ffn_type": "swiglu",
    },
}


def test_forward_and_backward():
    torch.manual_seed(0)
    m = build_model(TINY_CFG)
    x = torch.randint(0, 256, (2, 16))
    logits = m(x)
    assert logits.shape == (2, 16, 256)
    logits.sum().backward()
    assert any(p.grad is not None for p in m.parameters())


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    m = build_model(TINY_CFG).eval()
    x = torch.randint(0, 256, (1, 12))
    with torch.no_grad():
        full = m(x)
        cache = m.init_cache(1, 32, dtype=torch.float32)
        prefill = m.forward_step(x[:, :8], cache, 0)
        steps = [prefill]
        for i in range(8, 12):
            steps.append(m.forward_step(x[:, i:i + 1], cache, i))
        inc = torch.cat(steps, dim=1)
    max_diff = (full - inc).abs().max().item()
    assert max_diff < 1e-4, f"KV cache uyumsuzluğu: {max_diff}"


def test_arac_kod_sandbox():
    assert arac.kod("print(6 * 7)") == "42"
    assert arac.kod("print(sum(range(1, 11)))") == "55"
    # Tehlikeli modüller engellenmeli
    blocked = arac.kod("import os; print(os.listdir('.'))")
    assert blocked.startswith("Hata:")


def test_chat_calculator():
    calc = ChatCalculator()
    out = calc.respond("125 * 4")
    assert out is not None and "500" in out
