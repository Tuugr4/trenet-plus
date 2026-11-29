"""trenet-plus: 20-30M ölçeği için geliştirilmiş MLA + MTP mimari varyasyonları.

Yenilikler ve Hipotezler (trenet-1 tabanı üzerine):
1. Value Residual Learning (ResFormer / DenseFormer, `val_residual=True`):
   İlk katmanın V (Value) projeksiyonunu (`v_0`) sonraki tüm katmanların V projeksiyonuna
   öğrenilebilir bir skaler/katsayı (`lambda_v`) ile ekler:
     V_l = (1 - sigmoid(alpha_l)) * V_l + sigmoid(alpha_l) * V_0
   Ayrıca `embed_skip=True` ile ilk token gömmesini (`x_0`) her katman girişine öğrenilebilir
   bir katsayı ile karıştırır. Küçük ve orta derinlikli modellerde (11-16 katman) bilgi
   erozyonunu önler, hafıza kopyalama ve çok adımlı aritmetik başarısını artırır.

2. Gated MLA (`out_gate=True`):
   trenet-2'deki Gated Attention fikrini MLA'ya taşır. Attention çıktısını `wo` projeksiyonundan
   önce `sigmoid(wg(x))` ile kapılar (gate). Küçük modellerde "attention sink" gürültüsünü
   bastırır ve seçici kopyalamayı güçlendirir.

3. Short Depthwise Conv1d (`short_conv=True`):
   Attention öncesi veya Q/KV sıkıştırmasında yerel n-gram ve basamak komşuluğunu (carry/borrow)
   yakalamak için 3-4 genişlikli nedensel (causal) depthwise conv1d katmanı.

4. Relu² (`ffn_type="relu2"`):
   SwiGLU (3 matris: w1, w2, w3) yerine 2 matrisli Squared ReLU (`w2(relu(w1(x))^2)`).
   Aynı parametre bütçesinde %50 daha geniş gizli boyut (`ffn_hidden`) ve seyrek (sparse)
   aktivasyon sağlar.
"""
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

from .common import (RMSNorm, SwiGLU, TrenetBase, apply_rope, causal_sdpa, lm_loss, rope_slice, rope_tables)
from .trenet1 import MLACache


@dataclass
class TrenetPlusConfig:
    vocab_size: int = 8192
    dim: int = 384
    n_layers: int = 12
    n_heads: int = 6
    ffn_hidden: int = 1024
    kv_rank: int = 128
    qk_nope_dim: int = 32
    qk_rope_dim: int = 32
    v_dim: int = 64
    mtp: bool = True
    mtp_weight: float = 0.3
    mtp_depth: int = 1
    z_loss: float = 1e-4
    rope_base: float = 50000.0
    max_seq_len: int = 8192
    norm_eps: float = 1e-6
    # Mimari geliştirmeler:
    val_residual: bool = False     # Katman 0'ın V matrisini sonraki katmanlara aktar (ResFormer)
    embed_skip: bool = False       # Token embedding'ini (x_0) katmanlara öğrenilebilir katsayıyla ekle
    out_gate: bool = False         # MLA çıkışında sigmoid gate (wg)
    short_conv: int = 0            # >0 ise MLA girişinde causal depthwise Conv1d (ör. kernel_size=4)
    ffn_type: str = "swiglu"       # "swiglu" veya "relu2"
    qk_scale_learnable: bool = False  # Öğrenilebilir softmax sıcaklığı


class Relu2FFN(nn.Module):
    """Primer / NanoGPT-speedrun tarzı Squared ReLU FFN: 2 matris ile daha geniş ara katman ve yüksek seyreklik."""

    def __init__(self, dim, hidden):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden, bias=False)
        self.w2 = nn.Linear(hidden, dim, bias=False)
        self.w2.is_out_proj = True

    def forward(self, x):
        return self.w2(F.relu(self.w1(x)).square())


class CausalConvCache:
    def __init__(self, batch, dim, kernel_size, dtype, device):
        self.buf = torch.zeros(batch, dim, kernel_size - 1, dtype=dtype, device=device)

    def nbytes(self):
        return self.buf.numel() * self.buf.element_size()


class MLACachePlus:
    def __init__(self, batch, max_len, kv_rank, rope_dim, dtype, device, store_c0=False):
        self.c = torch.zeros(batch, max_len, kv_rank, dtype=dtype, device=device)
        self.kr = torch.zeros(batch, 1, max_len, rope_dim, dtype=dtype, device=device)
        self.c0 = torch.zeros(batch, max_len, kv_rank, dtype=dtype, device=device) if store_c0 else None

    def update(self, c, kr, start_pos, c0_new=None):
        if torch.is_tensor(start_pos):
            self.c.index_copy_(1, start_pos, c)
            self.kr.index_copy_(2, start_pos, kr)
            if self.c0 is not None and c0_new is not None:
                self.c0.index_copy_(1, start_pos, c0_new)
            return self.c, self.kr, self.c0
        end = start_pos + c.size(1)
        self.c[:, start_pos:end] = c
        self.kr[:, :, start_pos:end] = kr
        if self.c0 is not None and c0_new is not None:
            self.c0[:, start_pos:end] = c0_new
        return self.c[:, :end], self.kr[:, :, :end], (self.c0[:, :end] if self.c0 is not None else None)

    def nbytes(self):
        return self.c.numel() * self.c.element_size() + self.kr.numel() * self.kr.element_size()


class PlusCache:
    def __init__(self, mla_cache: MLACachePlus, conv_cache: CausalConvCache = None):
        self.mla = mla_cache
        self.conv = conv_cache

    def nbytes(self):
        return self.mla.nbytes() + (self.conv.nbytes() if self.conv is not None else 0)


class MLAPlus(nn.Module):
    ABSORB_MAX_T = 8

    def __init__(self, c: TrenetPlusConfig, layer_idx: int = 0):
        super().__init__()
        self.c = c
        self.layer_idx = layer_idx
        H, nope, rope, R = c.n_heads, c.qk_nope_dim, c.qk_rope_dim, c.kv_rank

        if c.short_conv > 0:
            self.conv_w = nn.Parameter(torch.zeros(c.dim, 1, c.short_conv))
            nn.init.uniform_(self.conv_w, -c.short_conv ** -0.5, c.short_conv ** -0.5)
        else:
            self.conv_w = None

        self.wq = nn.Linear(c.dim, H * (nope + rope), bias=False)
        self.q_norm = RMSNorm(nope + rope, c.norm_eps)
        self.wkv_a = nn.Linear(c.dim, R + rope, bias=False)
        self.kv_norm = RMSNorm(R, c.norm_eps)
        self.kr_norm = RMSNorm(rope, c.norm_eps)
        self.wk_b = nn.Linear(R, H * nope, bias=False)
        self.wv_b = nn.Linear(R, H * c.v_dim, bias=False)

        if c.val_residual and layer_idx > 0:
            # Başlangıçta 0.5 karışım (logit = 0.0), kafa başına ayrı öğrenilebilir
            self.v_lamb = nn.Parameter(torch.zeros(1, H, 1, 1))
        else:
            self.v_lamb = None

        if c.out_gate:
            self.wg = nn.Linear(c.dim, H * c.v_dim, bias=False)
        else:
            self.wg = None

        self.wo = nn.Linear(H * c.v_dim, c.dim, bias=False)
        self.wo.is_out_proj = True
        self.scale = (nope + rope) ** -0.5

    def _apply_conv(self, x, conv_cache: CausalConvCache = None):
        if self.conv_w is None:
            return x
        K = self.c.short_conv
        xt = x.transpose(1, 2)  # [B, D, T]
        if conv_cache is not None:
            xt_pad = torch.cat([conv_cache.buf.to(xt.dtype), xt], dim=-1)
            conv_cache.buf.copy_(xt_pad[..., -(K - 1):])
        else:
            xt_pad = F.pad(xt, (K - 1, 0))
        y = F.conv1d(xt_pad, self.conv_w.to(xt.dtype), groups=x.size(-1))
        return x + F.silu(y).transpose(1, 2) * 0.2  # Hafif yerel konum katkısı

    def forward(self, x, cos, sin, cache: PlusCache = None, start_pos=0, v0=None, c0=None):
        c = self.c
        B, T, _ = x.shape
        H, nope, rope, R = c.n_heads, c.qk_nope_dim, c.qk_rope_dim, c.kv_rank

        mla_cache = cache.mla if isinstance(cache, PlusCache) else cache
        conv_cache = cache.conv if isinstance(cache, PlusCache) else None

        x_in = self._apply_conv(x, conv_cache)

        q = self.q_norm(self.wq(x_in).view(B, T, H, nope + rope)).transpose(1, 2)
        q_nope, q_rope = q.split([nope, rope], dim=-1)
        q_rope = apply_rope(q_rope, cos, sin)
        ckv, kr = self.wkv_a(x_in).split([R, rope], dim=-1)
        ckv = self.kv_norm(ckv)                                         # [B,T,R]
        kr = apply_rope(self.kr_norm(kr).unsqueeze(1), cos, sin)        # [B,1,T,rope]
        if mla_cache is not None:
            ckv, kr, _ = mla_cache.update(ckv, kr, start_pos)
        Tk = ckv.size(1)

        if mla_cache is not None and T <= self.ABSORB_MAX_T:
            wk = self.wk_b.weight.view(H, nope, R)
            q_lat = torch.einsum("bhtn,hnr->bhtr", q_nope, wk)
            qa = torch.cat([q_lat, q_rope], dim=-1).reshape(B, H * T, R + rope)
            ka = torch.cat([ckv, kr.squeeze(1)], dim=-1)
            scores = torch.bmm(qa, ka.transpose(1, 2)).float() * self.scale
            j = torch.arange(Tk, device=x.device)
            qpos = start_pos + torch.arange(T, device=x.device)
            mask = (j[None, :] <= qpos[:, None]).repeat(H, 1)
            p = scores.masked_fill(~mask, float("-inf")).softmax(-1).to(ckv.dtype)
            o_lat = torch.bmm(p, ckv).view(B, H, T, R)
            y = torch.einsum("bhtr,hvr->bhtv", o_lat, self.wv_b.weight.view(H, c.v_dim, R))
            if self.v_lamb is not None and c0 is not None and v0 is not None:
                c0_full, wv0 = c0
                o_lat0 = torch.bmm(p, c0_full).view(B, H, T, R)
                y0 = torch.einsum("bhtr,hvr->bhtv", o_lat0, wv0)
                g = torch.sigmoid(self.v_lamb).to(y.dtype)
                y = (1.0 - g) * y + g * y0
            v_cur = True if self.layer_idx == 0 else v0
            c0_cur = (ckv, self.wv_b.weight.view(H, c.v_dim, R)) if self.layer_idx == 0 else c0
        else:
            k_nope = self.wk_b(ckv).view(B, Tk, H, nope).transpose(1, 2)
            v = self.wv_b(ckv).view(B, Tk, H, c.v_dim).transpose(1, 2)
            v_cur = v if self.layer_idx == 0 else v0
            c0_cur = (ckv, self.wv_b.weight.view(H, c.v_dim, R)) if (cache is not None and self.layer_idx == 0) else c0
            if self.v_lamb is not None and v0 is not None:
                g = torch.sigmoid(self.v_lamb).to(v.dtype)
                v = (1.0 - g) * v + g * v0
            k = torch.cat([k_nope, kr.expand(B, H, Tk, rope)], dim=-1)
            y = causal_sdpa(torch.cat([q_nope, q_rope], dim=-1), k, v, start_pos, scale=self.scale)

        y = y.transpose(1, 2).reshape(B, T, H * c.v_dim)
        if self.wg is not None:
            y = y * torch.sigmoid(self.wg(x))
        return self.wo(y), (v_cur if self.layer_idx == 0 else v0), c0_cur

    def make_cache(self, batch, max_len, dtype, device):
        mla = MLACachePlus(batch, max_len, self.c.kv_rank, self.c.qk_rope_dim, dtype, device)
        conv = CausalConvCache(batch, self.c.dim, self.c.short_conv, dtype, device) if self.c.short_conv > 0 else None
        return PlusCache(mla, conv)


class BlockPlus(nn.Module):
    def __init__(self, c: TrenetPlusConfig, layer_idx: int = 0):
        super().__init__()
        self.layer_idx = layer_idx
        self.attn_norm = RMSNorm(c.dim, c.norm_eps)
        self.attn = MLAPlus(c, layer_idx)
        self.ffn_norm = RMSNorm(c.dim, c.norm_eps)
        self.ffn = Relu2FFN(c.dim, c.ffn_hidden) if c.ffn_type == "relu2" else SwiGLU(c.dim, c.ffn_hidden)
        if c.embed_skip and layer_idx > 0:
            self.emb_lamb = nn.Parameter(torch.tensor(0.0))  # başlangıçta 0 katkı
        else:
            self.emb_lamb = None

    def forward(self, x, cos, sin, cache=None, start_pos=0, v0=None, x0=None, c0=None):
        if self.emb_lamb is not None and x0 is not None:
            x = x + self.emb_lamb.to(x.dtype) * x0
        h, v0, c0 = self.attn(self.attn_norm(x), cos, sin, cache, start_pos, v0=v0, c0=c0)
        x = x + h
        return x + self.ffn(self.ffn_norm(x)), v0, c0


class TrenetPlus(TrenetBase):
    def __init__(self, c: TrenetPlusConfig):
        super().__init__()
        self.config = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.dim)
        self.layers = nn.ModuleList([BlockPlus(c, i) for i in range(c.n_layers)])
        self.norm = RMSNorm(c.dim, c.norm_eps)
        if c.mtp:
            self.mtp_norm_h = RMSNorm(c.dim, c.norm_eps)
            self.mtp_norm_e = RMSNorm(c.dim, c.norm_eps)
            self.mtp_proj = nn.Linear(2 * c.dim, c.dim, bias=False)
            self.mtp_block = BlockPlus(c, layer_idx=0)  # MTP bloğu bağımsız v0
            self.mtp_out_norm = RMSNorm(c.dim, c.norm_eps)
        cos, sin = rope_tables(c.qk_rope_dim, c.max_seq_len, c.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.init_weights()

    def compile_targets(self):
        torch._dynamo.config.cache_size_limit = 64
        return list(self.layers) + ([self.mtp_block] if self.config.mtp else [])

    def trunk(self, idx, caches=None, start_pos=0):
        cos, sin = rope_slice(self.cos, self.sin, start_pos, idx.size(1))
        x0 = self.tok_emb(idx)
        h = x0
        v0, c0 = None, None
        for i, layer in enumerate(self.layers):
            h, v0, c0 = layer(h, cos, sin, caches[i] if caches else None, start_pos, v0=v0, x0=x0, c0=c0)
        return h

    def mtp_hidden(self, h, next_tokens, cache=None, start_pos=0):
        cos, sin = rope_slice(self.cos, self.sin, start_pos, h.size(1))
        z = self.mtp_proj(torch.cat([self.mtp_norm_h(h), self.mtp_norm_e(self.tok_emb(next_tokens))], dim=-1))
        out, _, _ = self.mtp_block(z, cos, sin, cache, start_pos)
        return self.mtp_out_norm(out)

    def forward(self, idx, targets=None):
        h = self.trunk(idx)
        logits = self.head(self.norm(h))
        if targets is None:
            return logits
        c = self.config
        ce = lm_loss(logits, targets)
        loss = ce + (c.z_loss * torch.logsumexp(logits.float(), -1).pow(2).mean() if c.z_loss else 0.0)
        metrics = {"lm_loss": ce.detach()}
        if c.mtp:
            hm = self.mtp_hidden(h[:, :-1], idx[:, 1:])
            mtp_loss = lm_loss(self.head(hm), targets[:, 1:])
            metrics["mtp_loss"] = mtp_loss.detach()
            loss = loss + c.mtp_weight * mtp_loss
        return loss, metrics

    def train_flops_per_token(self, seq_len):
        c = self.config
        n = self.num_params()
        attn = c.n_layers * (1 + c.mtp) * 6 * seq_len * c.n_heads * (c.qk_nope_dim + c.qk_rope_dim + c.v_dim)
        return 6 * n + attn

    def init_cache(self, batch, max_len, dtype=torch.bfloat16):
        dev = self.tok_emb.weight.device
        main = [l.attn.make_cache(batch, max_len, dtype, dev) for l in self.layers]
        mtp = self.mtp_block.attn.make_cache(batch, max_len, dtype, dev) if self.config.mtp else None
        return {"main": main, "mtp": mtp}

    def forward_step(self, idx, cache, start_pos, return_hidden=False):
        h = self.trunk(idx, cache["main"], start_pos)
        logits = self.head(self.norm(h))
        return (logits, h) if return_hidden else logits

    @staticmethod
    def cache_nbytes(cache):
        return sum(c.nbytes() for c in cache["main"])
