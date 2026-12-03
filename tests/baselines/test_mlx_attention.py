"""Checks the manual last-layer attention against mlx-lm's own attention output on a TINY randomly
initialised Qwen2 (a few KB of random weights; no checkpoint is loaded). Skipped without mlx-lm."""
import numpy as np
import pytest

mx = pytest.importorskip("mlx.core")
qwen2 = pytest.importorskip("mlx_lm.models.qwen2")

from src.baselines._lm import MLXLM, attention_weights  # noqa: E402


def _tiny():
    args = qwen2.ModelArgs(model_type="qwen2", hidden_size=32, num_hidden_layers=2, intermediate_size=64,
                           num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-6, vocab_size=64,
                           rope_theta=10000.0, tie_word_embeddings=True)
    mx.random.seed(0)
    m = qwen2.Model(args)
    mx.eval(m.parameters())
    return m


def test_attention_weights_reproduce_layer_attention():
    m = _tiny()
    block = m.model.layers[-1]
    attn = block.self_attn
    L = 7
    x = mx.random.normal((1, L, 32))
    w = attention_weights(block, x)  # [1, H, L, L]
    wn = np.array(w)
    assert wn.shape == (1, 4, L, L)
    np.testing.assert_allclose(wn.sum(-1), 1.0, atol=1e-5)
    assert np.allclose(np.triu(wn[0, 0], 1), 0.0)

    h = block.input_layernorm(x)
    v = attn.v_proj(h).reshape(1, L, 2, -1).transpose(0, 2, 1, 3)
    v = mx.repeat(v, 2, axis=1)
    o = (w @ v).transpose(0, 2, 1, 3).reshape(1, L, -1)
    manual = attn.o_proj(o)
    mask = mx.triu(mx.full((L, L), -np.inf), k=1)
    ref = attn(h, mask=mask)
    np.testing.assert_allclose(np.array(manual), np.array(ref), atol=1e-4)


def test_mlxlm_attention_hook_restores_layers():
    m = _tiny()
    lm = MLXLM.__new__(MLXLM)
    lm.model = m
    orig = m.model.layers[-1]
    a = lm.attention([1, 5, 9, 3])
    assert a.shape == (4, 4, 4)
    assert m.model.layers[-1] is orig
