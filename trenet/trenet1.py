"""trenet-1: Modern yoğun Transformer.

- MLA (Multi-head Latent Attention): KV düşük ranklı latent c_kv'ye sıkıştırılır; cache yalnızca
  c_kv + paylaşılan RoPE anahtarını tutar. Decode'da ağırlık absorpsiyonu ile K/V hiç açılmaz.
- QK-Norm: q, latent c_kv ve RoPE anahtarı RMSNorm'lanır (absorpsiyonla uyumlu).
- MTP (Multi-Token Prediction): ek blok t+2'yi tahmin eder; çıkarımda self-speculative decoding.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn

from .common import (RMSNorm, SwiGLU, TrenetBase, apply_rope, causal_sdpa, lm_loss, rope_slice, rope_tables)


@dataclass
class Trenet1Config:
    vocab_size: int = 32768
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    ffn_hidden: int = 2048
    kv_rank: int = 256
    qk_nope_dim: int = 64
    qk_rope_dim: int = 32
    v_dim: int = 64
    mtp: bool = True
    mtp_weight: float = 0.3
    mtp_depth: int = 1          # 1: yalnız t+2; 2: t+2 ve t+3 ... (ek derinlikler zincirleme, DeepSeek-V3 gibi)
    z_loss: float = 1e-4
    rope_base: float = 50000.0
    max_seq_len: int = 16384
    norm_eps: float = 1e-6


class MLACache:
    def __init__(self, batch, max_len, kv_rank, rope_dim, dtype, device):
        self.c = torch.zeros(batch, max_len, kv_rank, dtype=dtype, device=device)
        self.kr = torch.zeros(batch, 1, max_len, rope_dim, dtype=dtype, device=device)

    def update(self, c, kr, start_pos):
        if torch.is_tensor(start_pos):
            self.c.index_copy_(1, start_pos, c)
            self.kr.index_copy_(2, start_pos, kr)
            return self.c, self.kr
        end = start_pos + c.size(1)
        self.c[:, start_pos:end] = c
        self.kr[:, :, start_pos:end] = kr
        return self.c[:, :end], self.kr[:, :, :end]

    def nbytes(self):
        return self.c.numel() * self.c.element_size() + self.kr.numel() * self.kr.element_size()


class MLA(nn.Module):
    ABSORB_MAX_T = 8  # bu kadar veya daha az yeni token için absorbe edilmiş yol

    def __init__(self, c: Trenet1Config):
        super().__init__()
        self.c = c
        H, nope, rope, R = c.n_heads, c.qk_nope_dim, c.qk_rope_dim, c.kv_rank
        self.wq = nn.Linear(c.dim, H * (nope + rope), bias=False)
        self.q_norm = RMSNorm(nope + rope, c.norm_eps)
        self.wkv_a = nn.Linear(c.dim, R + rope, bias=False)
        self.kv_norm = RMSNorm(R, c.norm_eps)
        self.kr_norm = RMSNorm(rope, c.norm_eps)
        self.wk_b = nn.Linear(R, H * nope, bias=False)
        self.wv_b = nn.Linear(R, H * c.v_dim, bias=False)
        self.wo = nn.Linear(H * c.v_dim, c.dim, bias=False)
        self.wo.is_out_proj = True
        self.scale = (nope + rope) ** -0.5

    def forward(self, x, cos, sin, cache=None, start_pos=0):
        c = self.c
        B, T, _ = x.shape
        H, nope, rope, R = c.n_heads, c.qk_nope_dim, c.qk_rope_dim, c.kv_rank
        q = self.q_norm(self.wq(x).view(B, T, H, nope + rope)).transpose(1, 2)
        q_nope, q_rope = q.split([nope, rope], dim=-1)
        q_rope = apply_rope(q_rope, cos, sin)
        ckv, kr = self.wkv_a(x).split([R, rope], dim=-1)
        ckv = self.kv_norm(ckv)                                         # [B,T,R]
        kr = apply_rope(self.kr_norm(kr).unsqueeze(1), cos, sin)        # [B,1,T,rope]
        if cache is not None:
            ckv, kr = cache.update(ckv, kr, start_pos)
        Tk = ckv.size(1)

        if cache is not None and T <= self.ABSORB_MAX_T:
            # Absorbe yol: q_nope'u latent uzaya taşı, latent üzerinde MQA, sonra V'yi aç.
            wk = self.wk_b.weight.view(H, nope, R)
            q_lat = torch.einsum("bhtn,hnr->bhtr", q_nope, wk)
            # Tek KV başlığı (MQA): head ve zaman eksenlerini birleştirip iki bmm ile hesapla.
            # (SDPA'nın 288 boyutlu başlık için kerneli yok, math yoluna düşüp 8k bağlamda 7x yavaşlıyordu.)
            qa = torch.cat([q_lat, q_rope], dim=-1).reshape(B, H * T, R + rope)
            ka = torch.cat([ckv, kr.squeeze(1)], dim=-1)                  # [B,Tk,R+rope]
            scores = torch.bmm(qa, ka.transpose(1, 2)).float() * self.scale   # [B,H*T,Tk]
            j = torch.arange(Tk, device=x.device)
            qpos = start_pos + torch.arange(T, device=x.device)
            mask = (j[None, :] <= qpos[:, None]).repeat(H, 1)              # [H*T,Tk]
            p = scores.masked_fill(~mask, float("-inf")).softmax(-1).to(ckv.dtype)
            o_lat = torch.bmm(p, ckv).view(B, H, T, R)
            y = torch.einsum("bhtr,hvr->bhtv", o_lat, self.wv_b.weight.view(H, c.v_dim, R))
        else:
            k_nope = self.wk_b(ckv).view(B, Tk, H, nope).transpose(1, 2)
            v = self.wv_b(ckv).view(B, Tk, H, c.v_dim).transpose(1, 2)
            k = torch.cat([k_nope, kr.expand(B, H, Tk, rope)], dim=-1)
            y = causal_sdpa(torch.cat([q_nope, q_rope], dim=-1), k, v, start_pos, scale=self.scale)
        return self.wo(y.transpose(1, 2).reshape(B, T, H * c.v_dim))

    def make_cache(self, batch, max_len, dtype, device):
        return MLACache(batch, max_len, self.c.kv_rank, self.c.qk_rope_dim, dtype, device)


class Block(nn.Module):
    def __init__(self, c: Trenet1Config):
        super().__init__()
        self.attn_norm = RMSNorm(c.dim, c.norm_eps)
        self.attn = MLA(c)
        self.ffn_norm = RMSNorm(c.dim, c.norm_eps)
        self.ffn = SwiGLU(c.dim, c.ffn_hidden)

    def forward(self, x, cos, sin, cache=None, start_pos=0):
        x = x + self.attn(self.attn_norm(x), cos, sin, cache, start_pos)
        return x + self.ffn(self.ffn_norm(x))


class MTPModule(nn.Module):
    """Ek MTP derinliği: önceki MTP gizli durumu + emb(x_{i+k}) -> x_{i+k+1} tahmini."""

    def __init__(self, c: Trenet1Config):
        super().__init__()
        self.norm_h = RMSNorm(c.dim, c.norm_eps)
        self.norm_e = RMSNorm(c.dim, c.norm_eps)
        self.proj = nn.Linear(2 * c.dim, c.dim, bias=False)
        self.block = Block(c)
        self.out_norm = RMSNorm(c.dim, c.norm_eps)

    def forward(self, h, emb, cos, sin):
        return self.out_norm(self.block(self.proj(torch.cat([self.norm_h(h), self.norm_e(emb)], dim=-1)), cos, sin))


class Trenet1(TrenetBase):
    def __init__(self, c: Trenet1Config):
        super().__init__()
        self.config = c
        self.tok_emb = nn.Embedding(c.vocab_size, c.dim)
        self.layers = nn.ModuleList([Block(c) for _ in range(c.n_layers)])
        self.norm = RMSNorm(c.dim, c.norm_eps)
        if c.mtp:
            self.mtp_norm_h = RMSNorm(c.dim, c.norm_eps)
            self.mtp_norm_e = RMSNorm(c.dim, c.norm_eps)
            self.mtp_proj = nn.Linear(2 * c.dim, c.dim, bias=False)
            self.mtp_block = Block(c)
            self.mtp_out_norm = RMSNorm(c.dim, c.norm_eps)
            if c.mtp_depth > 1:
                self.mtp_more = nn.ModuleList([MTPModule(c) for _ in range(c.mtp_depth - 1)])
        cos, sin = rope_tables(c.qk_rope_dim, c.max_seq_len, c.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.init_weights()

    def compile_targets(self):
        more = [m.block for m in self.mtp_more] if (self.config.mtp and self.config.mtp_depth > 1) else []
        return list(self.layers) + ([self.mtp_block] if self.config.mtp else []) + more

    def trunk(self, idx, caches=None, start_pos=0):
        cos, sin = rope_slice(self.cos, self.sin, start_pos, idx.size(1))
        h = self.tok_emb(idx)
        for i, layer in enumerate(self.layers):
            h = layer(h, cos, sin, caches[i] if caches else None, start_pos)
        return h

    def mtp_hidden(self, h, next_tokens, cache=None, start_pos=0):
        """h_i (ana model) + emb(x_{i+1}) -> x_{i+2} tahmini için gizli durum."""
        cos, sin = rope_slice(self.cos, self.sin, start_pos, h.size(1))
        z = self.mtp_proj(torch.cat([self.mtp_norm_h(h), self.mtp_norm_e(self.tok_emb(next_tokens))], dim=-1))
        return self.mtp_out_norm(self.mtp_block(z, cos, sin, cache, start_pos))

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
            # x_{i+1} girdisi = idx[:, i+1] (maskelenmiş hedeflerden değil, SFT'de de doğru kalsın)
            hm = self.mtp_hidden(h[:, :-1], idx[:, 1:])
            mtp_loss = lm_loss(self.head(hm), targets[:, 1:])
            metrics["mtp_loss"] = mtp_loss.detach()
            if c.mtp_depth > 1:   # zincir: derinlik k, x_{i+k+1}'i tahmin eder; toplam ağırlık mtp_weight (derinliklerin ortalaması)
                for k, mod in enumerate(self.mtp_more, start=2):
                    cos, sin = rope_slice(self.cos, self.sin, 0, hm.size(1) - 1)
                    hm = mod(hm[:, :-1], self.tok_emb(idx[:, k:]), cos, sin)
                    lk = lm_loss(self.head(hm), targets[:, k:])
                    metrics[f"mtp{k}_loss"] = lk.detach()
                    mtp_loss = mtp_loss + lk
                mtp_loss = mtp_loss / c.mtp_depth
            loss = loss + c.mtp_weight * mtp_loss
        return loss, metrics

    def train_flops_per_token(self, seq_len):
        c = self.config
        n = self.num_params()  # bağlı embedding = lm head matmul
        attn = c.n_layers * (1 + c.mtp) * 6 * seq_len * c.n_heads * (c.qk_nope_dim + c.qk_rope_dim + c.v_dim)
        return 6 * n + attn

    # ------------------------------------------------------------ çıkarım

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

    @torch.no_grad()
    def generate_speculative(self, idx, max_new_tokens, eos_id=None):
        """MTP taslağı ile greedy self-speculative decoding (batch=1).

        Her iterasyonda ana model [n, taslak] iki tokeni birlikte işler; taslak doğruysa 2 token kazanılır.
        Çıktı, normal greedy üretim ile birebir aynıdır.
        """
        assert self.config.mtp and idx.size(0) == 1
        T0 = idx.size(1)
        cache = self.init_cache(1, T0 + max_new_tokens + 2)
        logits, h = self.forward_step(idx, cache, 0, return_hidden=True)
        n = logits[:, -1].argmax(-1, keepdim=True)                         # x_T0
        nxt = torch.cat([idx[:, 1:], n], dim=1)
        d = self.head(self.mtp_hidden(h, nxt, cache["mtp"], 0))[:, -1].argmax(-1, keepdim=True)
        out, L, iters, accepted = [n], T0, 0, 0
        while len(out) < max_new_tokens:
            if eos_id is not None and out[-1].item() == eos_id:
                break
            logits, h = self.forward_step(torch.cat([n, d], dim=1), cache, L, return_hidden=True)
            p = logits.argmax(-1)                                            # [1,2]
            iters += 1
            if p[0, 0].item() == d[0, 0].item():
                accepted += 1
                n_new = p[:, 1:2]
                out += [d, n_new]
                hm = self.mtp_hidden(h, torch.cat([d, n_new], dim=1), cache["mtp"], L)
                L += 2
            else:
                n_new = p[:, 0:1]
                out.append(n_new)
                hm = self.mtp_hidden(h[:, :1], n_new, cache["mtp"], L)
                L += 1
            n = n_new
            d = self.head(hm)[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([idx] + out, dim=1)[:, :T0 + max_new_tokens]
        self.last_spec_stats = {"iters": iters, "accepted": accepted,
                                "accept_rate": accepted / max(1, iters)}
        return seq
