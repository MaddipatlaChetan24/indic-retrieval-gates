"""Minimal step-wise LM helper for FLARE/DRAGIN on mlx-lm.

src/generate.generate() takes chat messages only; FLARE/DRAGIN must (a) continue a partially written
assistant answer and (b) read last-layer attention weights. This wrapper does both with the SAME
prompt template (src.generate.build_prompt) and the same greedy decode / full-distribution entropy /
first-line stop as generate(). It is only ever constructed inside a queue job (experiment-runner
passes in the already-loaded model); nothing here loads a model.

Interface used by flare.py / dragin.py (tests substitute a fake with the same methods):
    prompt(question, passages=None, prefix="") -> str
    generate(prompt_text, max_tokens) -> Gen
    attention(ids) -> np.ndarray [heads, L, L]   (last layer, causal softmax weights)
    encode(text) -> list[int];  decode(ids) -> str
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Gen:
    text: str
    ids: list[int]
    logprobs: list[float]
    entropy: list[float]
    finished: bool  # stopped by EOS / first-line stop (not by max_tokens)
    spans: list[tuple[int, int]] = field(default_factory=list)


def newline_stop(text: str) -> bool:
    """Same rule as src.generate.newline_stop: stop once a non-empty first line is complete."""
    return "\n" in text.lstrip()


def _layers(model):
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner.layers
    return model.layers


def attention_weights(block, x):
    """Softmax attention weights [B, H, L, L] of a Llama/Qwen2-style mlx-lm block for input x
    (recomputed from q_proj/k_proj/rope, since mlx uses fused SDPA and never materialises them)."""
    import mlx.core as mx

    attn = block.self_attn
    h = block.input_layernorm(x)
    B, L, _ = h.shape
    nh = getattr(attn, "n_heads", None) or attn.num_heads
    nkv = getattr(attn, "n_kv_heads", None) or getattr(attn, "num_key_value_heads", nh)
    q = attn.q_proj(h).reshape(B, L, nh, -1)
    k = attn.k_proj(h).reshape(B, L, nkv, -1)
    if hasattr(attn, "q_norm"):  # qwen3-style
        q, k = attn.q_norm(q), attn.k_norm(k)
    q, k = q.transpose(0, 2, 1, 3), k.transpose(0, 2, 1, 3)
    q, k = attn.rope(q), attn.rope(k)
    if nkv != nh:
        k = mx.repeat(k, nh // nkv, axis=1)
    scale = getattr(attn, "scale", q.shape[-1] ** -0.5)
    s = (q.astype(mx.float32) * scale) @ k.astype(mx.float32).transpose(0, 1, 3, 2)
    mask = mx.triu(mx.full((L, L), -np.inf, dtype=mx.float32), k=1)
    return mx.softmax(s + mask, axis=-1)


class MLXLM:
    def __init__(self, model, tok, build_prompt=None, stop_fn=newline_stop):
        if build_prompt is None:
            from src.generate import build_prompt
        self.model, self.tok, self.build_prompt, self.stop_fn = model, tok, build_prompt, stop_fn
        self.eos = set(getattr(tok, "eos_token_ids", None) or [tok.eos_token_id])

    def prompt(self, question, passages=None, prefix="") -> str:
        msgs = self.build_prompt(question, passages)
        s = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return s + prefix

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids))

    def generate(self, prompt_text: str, max_tokens: int = 64) -> Gen:
        import mlx.core as mx
        from mlx_lm.models.cache import make_prompt_cache

        from src.baselines._text import token_spans

        prompt = self.encode(prompt_text)
        cache = make_prompt_cache(self.model)
        logits = self.model(mx.array(prompt)[None], cache=cache)[:, -1, :]
        ids, lps, ents, finished = [], [], [], False
        for _ in range(max_tokens):
            logits = logits.astype(mx.float32)
            logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
            ent = -(mx.exp(logp) * logp).sum(axis=-1)
            nxt = mx.argmax(logits, axis=-1)
            lp = mx.take_along_axis(logp, nxt[:, None], axis=-1)
            mx.eval(nxt, lp, ent)
            t = int(nxt.item())
            if t in self.eos:
                finished = True
                break
            ids.append(t)
            lps.append(float(lp.item()))
            ents.append(float(ent.item()))
            if self.stop_fn is not None and self.stop_fn(self.decode(ids)):
                finished = True
                break
            logits = self.model(nxt[:, None], cache=cache)[:, -1, :]
        text, spans = token_spans(self.decode, ids)
        return Gen(text, ids, lps, ents, finished, spans)

    def attention(self, ids: list[int]) -> np.ndarray:
        """Last-layer attention weights [heads, L, L] for the token sequence `ids` alone
        (DRAGIN feeds only the generated tokens, without the prompt)."""
        import mlx.core as mx

        layers = _layers(self.model)
        i = len(layers) - 1
        orig, cap = layers[i], {}

        class _Hook:  # forwards attributes (e.g. llama's layer.use_sliding) to the wrapped layer
            def __call__(self, x, *a, **k):
                cap["w"] = attention_weights(orig, x)
                return orig(x, *a, **k)

            def __getattr__(self, name):
                return getattr(orig, name)

        layers[i] = _Hook()
        try:
            out = self.model(mx.array(list(ids))[None])
            mx.eval(out, cap["w"])
        finally:
            layers[i] = orig
        return np.array(cap["w"][0])
