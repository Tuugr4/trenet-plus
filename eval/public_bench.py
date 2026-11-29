"""Açık Türkçe benchmarklar (0-shot / few-shot log-olasılık değerlendirmesi).

Desteklenen 6 açık Türkçe test:
  - XCOPA-TR        (cambridgeltl/xcopa, test 500, şans %50)
  - HellaSwag-TR    (malhajar/hellaswag_tr-v0.2, ilk 2000, şans %25, acc_norm)
  - WinoGrande-TR   (malhajar/winogrande-tr-v0.2, validation 1266, şans %50)
  - ARC-TR          (malhajar/arc-tr-v0.2, test 1172, şans %25, acc_norm)
  - Belebele-TR     (facebook/belebele, tur_Latn 900, şans %25)
  - TurkishMMLU     (AYueksel/TurkishMMLU, 9 ders x 100, şans %20)

Kullanım:
  pip install datasets
  python eval/public_bench.py
  python eval/public_bench.py --tasks xcopa,belebele --limit 50
"""
import argparse
import ast
import json
import os
import random
import re
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from chat import ChatModel, DEFAULT_REPO  # noqa: E402

ALL_TASKS = ("xcopa", "hellaswag", "winogrande", "arc", "belebele", "tr_mmlu")
CHANCE = {"xcopa": 50.0, "hellaswag": 25.0, "winogrande": 50.0, "arc": 25.0, "belebele": 25.0, "tr_mmlu": 20.0}


def _list(x):
    return ast.literal_eval(x) if isinstance(x, str) else list(x)


def _hs_clean(t):
    t = re.sub(r"\[[^\]]*\]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def load_tasks(selected=ALL_TASKS, limit=None):
    from datasets import load_dataset
    T = {}

    if "xcopa" in selected:
        T["xcopa"] = []
        for r in load_dataset("cambridgeltl/xcopa", "tr", split="test"):
            p = r["premise"].strip().rstrip(".")
            conn = " çünkü" if r["question"] == "cause" else " bu yüzden"
            ch = [c[0].lower() + c[1:] for c in (r["choice1"], r["choice2"])]
            T["xcopa"].append((p + conn, [" " + c for c in ch], r["label"], "acc"))

    if "hellaswag" in selected:
        T["hellaswag"] = []
        for r in load_dataset("malhajar/hellaswag_tr-v0.2", split="validation").select(range(2000)):
            ends = _list(r["endings"])
            if len(ends) != 4 or str(r["label"]).strip() == "":
                continue
            T["hellaswag"].append((_hs_clean(r["ctx"]), [" " + _hs_clean(e) for e in ends], int(r["label"]), "norm"))

    if "winogrande" in selected:
        T["winogrande"] = []
        for r in load_dataset("malhajar/winogrande-tr-v0.2", split="validation"):
            s = r["sentence"]
            if "_" not in s or not r["answer"]:
                continue
            i = s.index("_")
            ctxs = [s[:i] + o for o in (r["option1"], r["option2"])]
            T["winogrande"].append((ctxs, [" " + s[i + 1:].strip()] * 2, int(r["answer"]) - 1, "partial"))

    if "arc" in selected:
        T["arc"] = []
        for r in load_dataset("malhajar/arc-tr-v0.2", split="test"):
            labels, texts = r["choices"]["label"], r["choices"]["text"]
            if r["answerKey"] not in labels:
                continue
            T["arc"].append((f"Soru: {r['question']}\nCevap:", [" " + t for t in texts], labels.index(r["answerKey"]), "norm"))

    if "belebele" in selected:
        T["belebele"] = []
        for r in load_dataset("facebook/belebele", "tur_Latn", split="test"):
            ch = [r[f"mc_answer{k}"] for k in range(1, 5)]
            T["belebele"].append((f"{r['flores_passage']}\nSoru: {r['question']}\nCevap:", [" " + c for c in ch],
                                  int(r["correct_answer_num"]) - 1, "acc"))

    if "tr_mmlu" in selected:
        T["tr_mmlu"] = []
        for subj in [
            "Biology", "Geography", "Chemistry", "History", "Mathematics",
            "Philosophy", "Physics", "Religion_and_Ethics", "Turkish_Language_and_Literature",
        ]:
            try:
                ds = load_dataset("AYueksel/TurkishMMLU", subj, split="test")
            except Exception:
                continue
            for r in ds:
                ch = _list(r["choices"])
                a = "ABCDE".index(r["answer"].strip()[0])
                T["tr_mmlu"].append((f"Soru: {r['question']}\nCevap:", [" " + str(c) for c in ch], a, "acc"))

    if limit:
        for k in T:
            T[k] = T[k][:limit]
    return T


def load_demos(selected=ALL_TASKS):
    from datasets import load_dataset
    D = {k: [] for k in selected}
    if "xcopa" in selected:
        for r in load_dataset("cambridgeltl/xcopa", "tr", split="validation"):
            p = r["premise"].strip().rstrip(".")
            c = [r["choice1"], r["choice2"]][r["label"]]
            D["xcopa"].append(p + (" çünkü" if r["question"] == "cause" else " bu yüzden") + " " + c[0].lower() + c[1:])
    if "hellaswag" in selected:
        for r in load_dataset("malhajar/hellaswag_tr-v0.2", split="validation").select(range(2000, 2200)):
            ends = _list(r["endings"])
            if len(ends) == 4 and str(r["label"]).strip():
                D["hellaswag"].append(_hs_clean(r["ctx"]) + " " + _hs_clean(ends[int(r["label"])]))
    if "winogrande" in selected:
        D["winogrande"] = [
            r["sentence"].replace("_", r["option1"] if r["answer"] == "1" else r["option2"])
            for r in load_dataset("malhajar/winogrande-tr-v0.2", split="train") if r["answer"]
        ]
    if "arc" in selected:
        for r in load_dataset("malhajar/arc-tr", "ARC-Challenge", split="train"):
            lab = r["choices"]["label"]
            if r["answerKey"] in lab:
                D["arc"].append(f"Soru: {r['question']}\nCevap: {r['choices']['text'][lab.index(r['answerKey'])]}")
    if "tr_mmlu" in selected:
        for subj in [
            "Biology", "Geography", "Chemistry", "History", "Mathematics",
            "Philosophy", "Physics", "Religion_and_Ethics", "Turkish_Language_and_Literature",
        ]:
            try:
                for r in load_dataset("AYueksel/TurkishMMLU", subj, split="dev"):
                    ch = _list(r["choices"])
                    D["tr_mmlu"].append(f"Soru: {r['question']}\nCevap: {ch['ABCDE'.index(r['answer'].strip()[0])]}")
            except Exception:
                pass
    return D


class Scorer:
    def __init__(self, model_dir=ROOT, repo_id=DEFAULT_REPO, device=None):
        self.bot = ChatModel(folder=model_dir, repo_id=repo_id, device=device)
        self.m = self.bot.model
        self.tok = self.bot.tok
        self.max_ctx = self.bot.max_ctx
        self.dev = self.bot.dev

    @torch.no_grad()
    def many(self, pairs, max_tokens=24576):
        """Toplu log-olasılık: uzunluğa göre sıralar, sağdan doldurur, tek geçişte puanlar."""
        enc = []
        for ctx, cont in pairs:
            c_ids = self.tok.encode(ctx).ids
            x_ids = self.tok.encode(ctx + cont).ids
            enc.append((x_ids[-self.max_ctx:], max(1, len(x_ids) - len(c_ids))))
        order = sorted(range(len(enc)), key=lambda i: len(enc[i][0]))
        out = [0.0] * len(enc)
        i = 0
        while i < len(order):
            j = i
            while j < len(order) and (j - i + 1) * len(enc[order[j]][0]) <= max_tokens:
                j += 1
            j = max(j, i + 1)
            grp = order[i:j]
            T = len(enc[grp[-1]][0])
            idx = torch.zeros(len(grp), T, dtype=torch.long)
            for r, k in enumerate(grp):
                ids = enc[k][0]
                idx[r, :len(ids)] = torch.tensor(ids)
            idx = idx.to(self.dev)
            lp = torch.log_softmax(self.m(idx)[:, :-1].float(), -1)
            tok_lp = lp.gather(-1, idx[:, 1:, None])[..., 0]
            for r, k in enumerate(grp):
                ids, n = enc[k]
                out[k] = tok_lp[r, len(ids) - 1 - n:len(ids) - 1].sum().item()
            i = j
        return out

    def items(self, items, prefixes=None, max_tokens=24576):
        pairs, spans = [], []
        for i, (ctx, conts, gold, kind) in enumerate(items):
            p = prefixes[i] if prefixes else ""
            if kind == "partial":
                ps = [(p + c, conts[0]) for c in ctx]
            else:
                ps = [(p + ctx, c) for c in conts]
            spans.append((len(pairs), len(ps), kind, conts))
            pairs += ps
        s = self.many(pairs, max_tokens=max_tokens)
        res = []
        for a, n, kind, conts in spans:
            v = s[a:a + n]
            if kind == "norm":
                v = [x / max(1, len(c.encode("utf-8"))) for x, c in zip(v, conts)]
            res.append(max(range(n), key=lambda i: v[i]))
        return res


def main():
    ap = argparse.ArgumentParser(description="trenet+ açık Türkçe benchmark değerlendirici")
    ap.add_argument("--model-dir", default=ROOT, help="config.json / tokenizer.json klasörü")
    ap.add_argument("--repo", default=DEFAULT_REPO, help="Hugging Face ağırlık reposu")
    ap.add_argument("--tasks", default=",".join(ALL_TASKS), help="Virgülle ayrılmış görev listesi")
    ap.add_argument("--shots", type=int, default=0, help="Few-shot örnek sayısı (0 = 0-shot)")
    ap.add_argument("--limit", type=int, default=None, help="Hızlı test için görev başı örnek sınırı")
    ap.add_argument("--max-tokens", type=int, default=24576, help="Toplu puanlama batch token tavanı")
    ap.add_argument("--out", default=None, help="Sonuçları JSON olarak kaydet")
    args = ap.parse_args()

    selected = tuple(t.strip() for t in args.tasks.split(",") if t.strip())
    for t in selected:
        if t not in ALL_TASKS:
            raise SystemExit(f"Bilinmeyen görev: {t}. Geçerli: {', '.join(ALL_TASKS)}")

    T = load_tasks(selected, limit=args.limit)
    D = load_demos(selected) if args.shots > 0 else {}
    prefixes = {}
    for task in T:
        rng = random.Random(1234)
        pool = D.get(task, [])
        prefixes[task] = [
            "".join(x + "\n\n" for x in rng.sample(pool, min(args.shots, len(pool)))) if pool else ""
            for _ in T[task]
        ]

    sc = Scorer(model_dir=args.model_dir, repo_id=args.repo)
    print(f"Model: {sc.bot.name} ({sc.m.num_params()/1e6:.1f}M param, {sc.dev}) | {args.shots}-shot\n", flush=True)

    scores = {}
    print(f"{'Test':14s} {'Soru':>6s} {'Şans':>7s} {'Skor':>7s}")
    print("-" * 38)
    for task, items in T.items():
        pred = sc.items(items, prefixes[task] if args.shots else None, max_tokens=args.max_tokens)
        ok = sum(p == it[2] for p, it in zip(pred, items))
        acc = 100.0 * ok / max(1, len(items))
        scores[task] = round(acc, 2)
        print(f"{task:14s} {len(items):6d} {CHANCE[task]:6.1f}% {acc:6.2f}%", flush=True)

    avg = sum(scores.values()) / max(1, len(scores))
    print("-" * 38)
    print(f"{'Ortalama':14s} {sum(len(v) for v in T.values()):6d} {'':>7s} {avg:6.2f}%")

    if args.out:
        payload = {"model": sc.bot.name, "shots": args.shots, "scores": scores, "average": round(avg, 2)}
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(payload, f, ensure_ascii=False, indent=2)
        print(f"\nKaydedildi: {args.out}")


if __name__ == "__main__":
    main()
