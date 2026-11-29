"""Ortak yapı taşları: RMSNorm, SwiGLU, RoPE, attention yardımcıları, KV cache, Muon."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return F.rms_norm(x, (x.size(-1),), self.weight.to(x.dtype), self.eps)


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w3 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w2.is_out_proj = True

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


# ---------------------------------------------------------------- RoPE

def rope_tables(head_dim, max_len, base):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
    freqs = torch.outer(torch.arange(max_len, dtype=torch.float32), inv)
    return freqs.cos(), freqs.sin()


def rope_slice(cos, sin, start_pos, T):
    """start_pos int ise dilim; tensor ise (CUDA graph decode, T=1) index_select."""
    if torch.is_tensor(start_pos):
        return cos.index_select(0, start_pos), sin.index_select(0, start_pos)
    return cos[start_pos:start_pos + T], sin[start_pos:start_pos + T]


def apply_rope(x, cos, sin):
    """x: [B, H, T, D]; cos/sin: [T, D/2] (pozisyona göre önceden dilimlenmiş)."""
    x1, x2 = x.float().chunk(2, dim=-1)
    y = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return y.type_as(x)


# ---------------------------------------------------------------- attention

# Windows wheel'lerinde FlashAttention yok; enable_gqa ile memory-efficient kernel de devre dışı kalıyor ve
# T×T matrisi oluşturan math yoluna düşülüyor (14x yavaş). cuDNN hem GQA'yı hem farklı V boyutunu destekliyor.
_SDPA_PRIORITY = [SDPBackend.CUDNN_ATTENTION, SDPBackend.FLASH_ATTENTION,
                  SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def causal_sdpa(q, k, v, start_pos, scale=None, enable_gqa=False):
    """q: [B,H,Tq,D], k/v: [B,Hkv,Tk,D]; sorgular start_pos..start_pos+Tq-1 konumlarında."""
    if q.is_cuda:
        with sdpa_kernel(_SDPA_PRIORITY, set_priority=True):
            return _causal_sdpa(q, k, v, start_pos, scale, enable_gqa)
    return _causal_sdpa(q, k, v, start_pos, scale, enable_gqa)


def _causal_sdpa(q, k, v, start_pos, scale, enable_gqa):
    tq, tk = q.size(-2), k.size(-2)
    if torch.is_tensor(start_pos):  # statik decode: tüm buffer + konum maskesi
        mask = (torch.arange(tk, device=q.device) <= start_pos).view(1, 1, 1, tk)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, enable_gqa=enable_gqa)
    if tq == tk:
        return F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=scale, enable_gqa=enable_gqa)
    if tq == 1:
        return F.scaled_dot_product_attention(q, k, v, scale=scale, enable_gqa=enable_gqa)
    i = torch.arange(tq, device=q.device)[:, None] + start_pos
    j = torch.arange(tk, device=q.device)[None, :]
    return F.scaled_dot_product_attention(q, k, v, attn_mask=j <= i, scale=scale, enable_gqa=enable_gqa)


class KVCache:
    def __init__(self, batch, n_heads, max_len, head_dim, dtype, device, v_dim=None):
        self.k = torch.zeros(batch, n_heads, max_len, head_dim, dtype=dtype, device=device)
        self.v = torch.zeros(batch, n_heads, max_len, v_dim or head_dim, dtype=dtype, device=device)

    def update(self, k, v, start_pos):
        if torch.is_tensor(start_pos):
            self.k.index_copy_(2, start_pos, k)
            self.v.index_copy_(2, start_pos, v)
            return self.k, self.v
        end = start_pos + k.size(2)
        self.k[:, :, start_pos:end] = k
        self.v[:, :, start_pos:end] = v
        return self.k[:, :, :end], self.v[:, :, :end]

    def nbytes(self):
        return self.k.numel() * self.k.element_size() + self.v.numel() * self.v.element_size()


class Attention(nn.Module):
    """GQA + QK-Norm + RoPE, isteğe bağlı sigmoid output gate (Gated Attention)."""

    def __init__(self, dim, n_heads, n_kv_heads, out_gate=False, eps=1e-6):
        super().__init__()
        self.n_heads, self.n_kv_heads = n_heads, n_kv_heads
        self.head_dim = dim // n_heads
        hd = self.head_dim
        self.wq = nn.Linear(dim, n_heads * hd, bias=False)
        self.wk = nn.Linear(dim, n_kv_heads * hd, bias=False)
        self.wv = nn.Linear(dim, n_kv_heads * hd, bias=False)
        self.wo = nn.Linear(n_heads * hd, dim, bias=False)
        self.wo.is_out_proj = True
        self.wg = nn.Linear(dim, n_heads * hd, bias=False) if out_gate else None
        self.q_norm = RMSNorm(hd, eps)
        self.k_norm = RMSNorm(hd, eps)

    def forward(self, x, cos, sin, cache=None, start_pos=0):
        B, T, _ = x.shape
        hd = self.head_dim
        q = self.q_norm(self.wq(x).view(B, T, self.n_heads, hd)).transpose(1, 2)
        k = self.k_norm(self.wk(x).view(B, T, self.n_kv_heads, hd)).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:
            k, v = cache.update(k, v, start_pos)
        y = causal_sdpa(q, k, v, start_pos, enable_gqa=self.n_heads != self.n_kv_heads)
        y = y.transpose(1, 2).reshape(B, T, -1)
        if self.wg is not None:
            y = y * torch.sigmoid(self.wg(x))
        return self.wo(y)

    def make_cache(self, batch, max_len, dtype, device):
        return KVCache(batch, self.n_kv_heads, max_len, self.head_dim, dtype, device)


# ---------------------------------------------------------------- kayıp

def lm_loss(logits, targets, z_loss=0.0):
    logits = logits.float()
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1, reduction="sum"
    ) / targets.ne(-1).sum().clamp_min(1)
    if z_loss:
        loss = loss + z_loss * torch.logsumexp(logits, dim=-1).pow(2).mean()
    return loss


# ---------------------------------------------------------------- temel model

class TrenetBase(nn.Module):
    """Üç mimarinin ortak arayüzü.

    forward(idx, targets)            -> (loss, metrics)    [eğitim]
    forward(idx)                     -> logits             [değerlendirme]
    init_cache(batch, max_len)       -> cache
    forward_step(idx, cache, start)  -> logits [B,T,V]     [cache'li çıkarım]
    """

    def init_weights(self, std=0.02):
        for name, m in self.named_modules():
            if isinstance(m, nn.Linear):
                if getattr(m, "is_out_proj", False):
                    nn.init.zeros_(m.weight)
                else:
                    nn.init.normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Embedding):
                nn.init.normal_(m.weight, std=std)

    def num_params(self, non_embedding=False):
        n = sum(p.numel() for p in self.parameters())
        if non_embedding:
            n -= self.tok_emb.weight.numel()
        return n

    def head(self, h):
        return F.linear(h, self.tok_emb.weight)

    def compile_blocks(self, **kw):
        for mod in self.compile_targets():
            mod.compile(**kw)

    def train_flops_per_token(self, seq_len):
        raise NotImplementedError


# ---------------------------------------------------------------- Muon optimizer

def zeropower_via_newtonschulz5(G, steps=5):
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
    transposed = G.size(-2) > G.size(-1)
    if transposed:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.mT
    return X


class Muon(torch.optim.Optimizer):
    """MomentUm Orthogonalized by Newton-Schulz (Keller Jordan). Sadece 2D gizli matrisler için."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, weight_decay=0.0, ns_steps=5):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      weight_decay=weight_decay, ns_steps=ns_steps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.lerp_(g, 1 - group["momentum"])
                g = g.lerp(buf, group["momentum"]) if group["nesterov"] else buf
                u = zeropower_via_newtonschulz5(g, group["ns_steps"])
                p.mul_(1 - group["lr"] * group["weight_decay"])
                p.add_(u.to(p.dtype), alpha=-group["lr"] * max(1.0, p.size(-2) / p.size(-1)) ** 0.5)


def build_optimizers(model, muon_lr=0.02, adam_lr=3e-3, weight_decay=0.01, betas=(0.9, 0.95)):
    """2D gizli matrisler -> Muon; embedding, norm, skaler, conv -> AdamW."""
    muon_params, adam_decay, adam_no_decay = [], [], []
    emb = model.tok_emb.weight
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p is emb:
            adam_decay.append(p)
        elif p.ndim == 2:
            muon_params.append(p)
        else:
            adam_no_decay.append(p)
    muon = Muon(muon_params, lr=muon_lr, weight_decay=weight_decay)
    adam = torch.optim.AdamW(
        [dict(params=adam_decay, weight_decay=weight_decay), dict(params=adam_no_decay, weight_decay=0.0)],
        lr=adam_lr, betas=betas, fused=torch.cuda.is_available())
    for opt in (muon, adam):
        for g in opt.param_groups:
            g["base_lr"] = g["lr"]
    return [muon, adam]


def wsd_lr_factor(step, total_steps, warmup_frac=0.02, decay_frac=0.2):
    """Warmup-Stable-Decay çizelgesi."""
    warmup = max(1, int(total_steps * warmup_frac))
    decay_start = int(total_steps * (1 - decay_frac))
    if step < warmup:
        return (step + 1) / warmup
    if step < decay_start:
        return 1.0
    return max(0.0, (total_steps - step) / max(1, total_steps - decay_start))


def zero_cache(obj):
    """Cache yapısındaki tüm tensorları yerinde sıfırla (graph yakalama sonrası)."""
    if torch.is_tensor(obj):
        obj.zero_()
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            zero_cache(o)
    elif isinstance(obj, dict):
        for o in obj.values():
            zero_cache(o)
    elif hasattr(obj, "__dict__"):
        for o in vars(obj).values():
            zero_cache(o)


class GraphDecoder:
    """Tek tokenlik decode adımını CUDA Graph olarak yakalar (Python/launch overhead'i ortadan kalkar).

    Kullanım: cache = model.init_cache(...); dec = GraphDecoder(model, cache, B); <prefill>; dec(tok, pos)
    Yakalama cache'i kirletir, bu yüzden prefill'den ÖNCE kurulmalı (sonunda cache sıfırlanır).
    """

    def __init__(self, model, cache, batch, **step_kwargs):
        dev = next(model.parameters()).device
        self.tok = torch.zeros(batch, 1, dtype=torch.long, device=dev)
        self.pos = torch.zeros(1, dtype=torch.long, device=dev)
        step = lambda: model.forward_step(self.tok, cache, self.pos, **step_kwargs)  # noqa: E731
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                step()
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph), torch.no_grad():
            self.out = step()
        zero_cache(cache)

    def __call__(self, tok, pos):
        self.tok.copy_(tok)
        self.pos.fill_(pos)
        self.graph.replay()
        return self.out


@torch.no_grad()
def generate(model, idx, max_new_tokens, temperature=0.0, top_k=None, eos_id=None, **step_kwargs):
    """Cache'li basit üretim (greedy veya örnekleme)."""
    B, T0 = idx.shape
    cache = model.init_cache(B, T0 + max_new_tokens, **{k: v for k, v in step_kwargs.items() if k == "num_steps"})
    logits = model.forward_step(idx, cache, 0, **step_kwargs)[:, -1]
    out = []
    pos = T0
    for _ in range(max_new_tokens):
        nxt = sample(logits, temperature, top_k)
        out.append(nxt)
        if eos_id is not None and B == 1 and nxt.item() == eos_id:
            break
        logits = model.forward_step(nxt, cache, pos, **step_kwargs)[:, -1]
        pos += 1
    return torch.cat([idx] + out, dim=1)


def sample(logits, temperature=0.0, top_k=None):
    if temperature <= 0:
        return logits.argmax(-1, keepdim=True)
    logits = logits.float() / temperature
    if top_k:
        v, _ = torch.topk(logits, top_k)
        logits[logits < v[:, [-1]]] = -float("inf")
    return torch.multinomial(F.softmax(logits, -1), 1)
