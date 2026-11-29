"""trenet+-v3.5 ile sohbet (düşünme <|think|> ve araç <|kod|>/<|ara|>/<|rastgele|> destekli).

  python chat.py
  python chat.py --temperature 0.3 --dusun --aracsiz --no-calculator
  Komutlar: /yeni (geçmişi sil), /sicaklik <x>, /dusun, /arac, /cik
"""
import argparse
import json
import os
import re
import sys
import time

import torch
from safetensors.torch import load_file
from tokenizers import Tokenizer

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
from trenet import build_model  # noqa: E402
from trenet.common import sample  # noqa: E402
from chat_calculator import ChatCalculator  # noqa: E402
import arac as _arac  # noqa: E402


DEFAULT_REPO = "Tugrases/trenet-plus-v3.5"


def resolve_weights(folder, repo_id=DEFAULT_REPO):
    local_weights = os.path.join(folder, "model.safetensors")
    if os.path.exists(local_weights):
        return local_weights
    from huggingface_hub import hf_hub_download
    print(f"Ağırlıklar indiriliyor: {repo_id} (model.safetensors)...", flush=True)
    return hf_hub_download(repo_id=repo_id, filename="model.safetensors")


class ChatModel:
    def __init__(self, folder=ROOT, repo_id=DEFAULT_REPO, device=None):
        cfg = json.load(open(os.path.join(folder, "config.json"), encoding="utf-8"))
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model(cfg)
        weights_path = resolve_weights(folder, repo_id=repo_id)
        self.model.load_state_dict(load_file(weights_path))
        self.model.eval().to(self.dev)
        if self.dev == "cuda":
            self.model.to(torch.bfloat16)
        self.tok = Tokenizer.from_file(os.path.join(folder, "tokenizer.json"))
        self.arac = {
            self.tok.token_to_id(f"<|/{a}|>"): (a, self.tok.token_to_id(f"<|{a}|>"))
            for a in ("kod", "ara", "rastgele")
            if self.tok.token_to_id(f"<|/{a}|>") is not None
        }
        self.arac_all = [
            tid for t in ("<|kod|>", "<|/kod|>", "<|ara|>", "<|/ara|>", "<|rastgele|>", "<|/rastgele|>", "<|sonuc|>", "<|/sonuc|>")
            if (tid := self.tok.token_to_id(t)) is not None
        ]
        self.sonuc_end = self.tok.token_to_id("<|/sonuc|>")
        self.think_end = self.tok.token_to_id("<|/think|>")
        self.stop = {self.tok.token_to_id(t) for t in ("<|endoftext|>", "<|user|>") if self.tok.token_to_id(t) is not None}
        self.free_ids = {i for t, i in self.tok.get_vocab().items() if not any(ch.isalpha() for ch in self.tok.decode([i]))}
        self.max_ctx = cfg.get("max_context", 4096)
        self.name = cfg.get("name", "trenet+-v3.5")
        self.last_tools = []
        self.last_thought = ""
        self.last_raw = ""
        self.last_n_tok = 0

    @staticmethod
    def format(history, user_msg):
        s = "".join(f"<|user|>\n{u}\n<|assistant|>\n{a}\n" for u, a in history)
        if os.environ.get("TRENET_ARAC") == "0":
            s = "<|system|>\naraçlar: kapalı\n" + s
        return s + f"<|user|>\n{user_msg}\n<|assistant|>\n" + ("<|think|>" if os.environ.get("TRENET_DUSUN") == "1" else "")

    @torch.no_grad()
    def reply(self, history, user_msg, max_new=320, temperature=0.3, top_k=40, rep_penalty=1.15, no_repeat=4, on_text=None):
        self.last_tools = []
        self.last_n_tok = 0
        tool_budget = 512 if self.arac else 0
        ids = self.tok.encode(self.format(history, user_msg)).ids
        ids = ids[-(self.max_ctx - max_new - tool_budget):]
        idx = torch.tensor([ids], device=self.dev)
        ids_cap = idx.size(1) + max_new + tool_budget
        cache = self.model.init_cache(
            1, ids_cap + 1,
            **({} if self.dev == "cuda" else {"dtype": torch.float32}),
        )
        logits = self.model.forward_step(idx, cache, 0)[:, -1].float()
        out, pos, last_tool_end = [], idx.size(1), 0
        seen_tools = set()
        tools_disabled = os.environ.get("TRENET_ARAC") == "0"

        for _ in range(max_new):
            cut = 0
            for marker in (self.think_end, self.sonuc_end):
                if marker is not None and marker in out:
                    cut = max(cut, len(out) - out[::-1].index(marker))
            pen = out[cut:]
            if self.arac_all and (tools_disabled or len(self.last_tools) >= 2):
                logits[0, self.arac_all] = -float("inf")
            rec = [t for t in set(pen[-64:]) if t not in self.free_ids] if rep_penalty != 1.0 else []
            if rec:
                recent = torch.tensor(rec, device=self.dev)
                vals = logits[0, recent]
                logits[0, recent] = torch.where(vals > 0, vals / rep_penalty, vals * rep_penalty)
            if no_repeat and len(pen) >= no_repeat - 1:
                ctx = tuple(pen[-(no_repeat - 1):])
                if not any(t in self.free_ids for t in ctx):
                    banned = {
                        pen[i + no_repeat - 1]
                        for i in range(len(pen) - no_repeat + 1)
                        if tuple(pen[i:i + no_repeat - 1]) == ctx
                    } - self.free_ids
                    if banned:
                        logits[0, list(banned)] = -float("inf")
            if no_repeat and len(pen) >= 9:
                ctx10 = tuple(pen[-9:])
                banned10 = {pen[i + 9] for i in range(len(pen) - 9) if tuple(pen[i:i + 9]) == ctx10}
                if banned10:
                    logits[0, list(banned10)] = -float("inf")

            nxt = sample(logits, temperature, top_k)
            t = nxt.item()
            if t in self.stop:
                break
            out.append(t)
            if on_text is not None:
                on_text(self.tok.decode(out, skip_special_tokens=False))
            logits = self.model.forward_step(nxt, cache, pos)[:, -1].float()
            pos += 1

            if t in self.arac and not tools_disabled and len(self.last_tools) < 2:
                ad, acilis = self.arac[t]
                bas = len(out) - 1 - out[::-1].index(acilis) if acilis in out[last_tool_end:] else None
                if bas is not None and bas >= last_tool_end:
                    icerik = self.tok.decode(out[bas + 1:-1], skip_special_tokens=False)
                    tool_key = (ad, icerik.strip())
                    if tool_key in seen_tools:
                        tools_disabled = True
                    else:
                        seen_tools.add(tool_key)
                        sonuc = _arac.calistir(ad, icerik)
                        if sonuc is not None:
                            ek = self.tok.encode("<|sonuc|>" + sonuc + "<|/sonuc|>").ids
                            ek = ek[:max(0, ids_cap - pos - 8)]
                            if ek:
                                logits = self.model.forward_step(torch.tensor([ek], device=self.dev), cache, pos)[:, -1].float()
                                pos += len(ek)
                                out += ek
                                last_tool_end = len(out)
                                self.last_tools.append((ad, icerik, sonuc))
                                if on_text is not None:
                                    on_text(self.tok.decode(out, skip_special_tokens=False))
            if pos >= ids_cap - 2:
                break

        self.last_n_tok = len(out)
        raw_text = self.tok.decode(out, skip_special_tokens=False).split("<|assistant|>")[0]
        clean_raw = re.sub(r"<\|think\|>.*?<\|/think\|>\n?", "", raw_text, flags=re.S)
        clean_raw = re.sub(r"<\|(kod|ara|rastgele|sonuc)\|>[^<]*$", "", clean_raw, flags=re.S)
        text = re.sub(r"<\|(kod|ara|rastgele)\|>.*?<\|/\1\|>(<\|sonuc\|>.*?<\|/sonuc\|>)?", "", raw_text, flags=re.S)
        text = re.sub(r"<\|(kod|ara|rastgele|sonuc)\|>.*$", "", text, flags=re.S)
        self.last_thought = ""
        if "<|/think|>" in text:
            thought, text = text.split("<|/think|>", 1)
            self.last_thought = thought.replace("<|think|>", "").strip()
        text = re.sub(r"<\|/?(kod|ara|rastgele|sonuc|think|endoftext)\|>", "", text).strip()
        arac_hatali = any(s.startswith("Hata:") for _, _, s in self.last_tools)
        self.last_raw = text if (arac_hatali or not self.last_tools) else clean_raw.replace("<|endoftext|>", "").strip()
        return text


class Akis:
    def __init__(self):
        self.dus = os.environ.get("TRENET_DUSUN") == "1"
        self.yazilan = ""

    def gorunur(self, metin):
        m = metin.replace("<|endoftext|>", "")
        m = re.sub(
            r"<\|(kod|ara|rastgele)\|>(.*?)<\|/\1\|><\|sonuc\|>(.*?)<\|/sonuc\|>",
            lambda g: f"\n  [araç <|{g.group(1)}|>: {g.group(2).strip().replace(chr(10), '; ')} -> {g.group(3).strip()}]\n",
            m, flags=re.S,
        )
        m = re.sub(r"<\|(kod|ara|rastgele)\|>.*$", " [araç çalışıyor...]", m, flags=re.S)
        dus = self.dus or m.startswith("<|think|>")
        m = m.replace("<|think|>", "")
        if not dus:
            return "trenet> " + m.lstrip("\n")
        if "<|/think|>" in m:
            once, sonra = m.split("<|/think|>", 1)
            return "  (düşünüyor: " + once.strip() + ")\ntrenet> " + sonra.lstrip("\n")
        return "  (düşünüyor: " + m

    def __call__(self, metin):
        g = self.gorunur(metin)
        if not g.startswith(self.yazilan):
            print("\r" + " " * len(self.yazilan) + "\r", end="")
            self.yazilan = ""
        print(g[len(self.yazilan):], end="", flush=True)
        self.yazilan = g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default=ROOT, help="config.json / tokenizer.json klasörü")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face ağırlık reposu")
    ap.add_argument("--temperature", type=float, default=0.3)
    ap.add_argument("--no-calculator", action="store_true")
    ap.add_argument("--aracsiz", action="store_true")
    ap.add_argument("--dusun", action="store_true")
    args = ap.parse_args()
    if args.dusun:
        os.environ["TRENET_DUSUN"] = "1"
    if args.aracsiz:
        os.environ["TRENET_ARAC"] = "0"
    bot = ChatModel(folder=args.model_dir, repo_id=args.repo)
    temp = args.temperature
    calc = None if args.no_calculator else ChatCalculator()
    print(f"{bot.name} ({bot.model.num_params() / 1e6:.2f}M param, {bot.dev})")
    print("komutlar: /yeni  /sicaklik <x>  /dusun  /arac  /cik\n")
    history = []
    while True:
        try:
            u = input("sen> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not u:
            continue
        if u == "/cik":
            break
        if u == "/yeni":
            history = []
            if calc is not None:
                calc.reset()
            print("(geçmiş silindi)\n")
            continue
        if u.startswith("/sicaklik"):
            try:
                temp = float(u.split()[1])
                print(f"(sıcaklık = {temp})\n")
            except Exception:
                print("Kullanım: /sicaklik 0.3\n")
            continue
        if u == "/dusun":
            cur = os.environ.get("TRENET_DUSUN") == "1"
            os.environ["TRENET_DUSUN"] = "0" if cur else "1"
            print(f"(zorunlu düşünme = {'AÇIK' if not cur else 'OTOMATİK'})\n")
            continue
        if u == "/arac":
            cur = os.environ.get("TRENET_ARAC") == "0"
            os.environ["TRENET_ARAC"] = "1" if cur else "0"
            print(f"(araçlar = {'AÇIK' if cur else 'KAPALI'})\n")
            continue

        t0 = time.perf_counter()
        a = calc.respond(u) if calc is not None else None
        calculated = a is not None
        if not calculated:
            akis = Akis()
            a = bot.reply(history, u, temperature=temp, on_text=akis)
            print()
            if akis.yazilan.startswith("  (düşünüyor") and "\ntrenet> " not in akis.yazilan:
                print(f"trenet> {a}")
        else:
            print(f"trenet> {a}")
        dt = time.perf_counter() - t0
        n_tok = bot.last_n_tok or len(bot.tok.encode(a).ids)
        src = "hesaplayıcı" if calculated else f"{n_tok / max(dt, 1e-6):.0f} tok/s"
        print(f"        [{src}]\n")
        gecmis_a = bot.last_raw if (not calculated and bot.last_tools) else a
        if os.environ.get("TRENET_DUSUN") == "1" and not calculated and bot.last_thought:
            gecmis_a = f"<|think|>{bot.last_thought}<|/think|>\n{a}"
        history.append((u, gecmis_a))
        history = history[-6:]


if __name__ == "__main__":
    main()
