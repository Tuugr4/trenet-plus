"""trenet araç çalıştırıcı (2026-11-22). Model şu etiketleri üretir, sistem çalıştırıp <|sonuc|>…<|/sonuc|> ile geri verir:
  <|kod|>python kodu<|/kod|>          -> kısıtlı alt süreçte çalışır (3 sn, ağ/dosya yasak), stdout döner
  <|ara|>sorgu<|/ara|>                -> web arama (şimdilik Türkçe Vikipedi API), en çok 3 sonuç
  <|rastgele|>tanım<|/rastgele|>      -> "zar", "zar 2", "yazı tura", "sayı 1 100", "seç: a | b | c"
Eğitim verisi (uzak/arac_veri.py) aynı biçimleri kullanır: bicim_ara(), rastgele()."""
import json
import os
import random
import re
import subprocess
import sys
import urllib.parse
import urllib.request

IZINLI = {"math", "random", "statistics", "datetime", "fractions", "itertools", "collections", "functools", "string", "decimal"}
YASAK = re.compile(r"\b(open|exec|eval|compile|__import__|input|globals|locals|getattr|setattr|delattr|breakpoint|exit|quit)\s*\(|__\w+__|\bos\b|\bsys\b|subprocess|socket|shutil|pathlib|importlib|ctypes")


def _temizle_kod(src, virgul_duzelt=False):
    s = src.replace("×", "*").replace("÷", "/").replace("−", "-")
    if virgul_duzelt:
        # Türkçe ondalık virgülü (ör. 12,5 / 100 veya * 0,25) noktaya çevir; range(1, 7) / [1, 2] dokunmaz
        s = re.sub(r"(?<=[\s(\+\-\*/=])(\d+),(\d+)(?=[\s)\+\-\*/;]|$)", r"\1.\2", s)
    return s


def _calistir_py(src, zaman=3):
    for m in re.finditer(r"^\s*(?:from\s+(\w+)|import\s+([\w, ]+))", src, re.M):
        mods = [m.group(1)] if m.group(1) else [x.strip().split(" ")[0] for x in m.group(2).split(",")]
        if any(x not in IZINLI for x in mods):
            return None, "Hata: bu modül kullanılamaz."
    if YASAK.search(src):
        return None, "Hata: bu işlem kullanılamaz."
    try:
        r = subprocess.run([sys.executable, "-I", "-S", "-X", "utf8", "-c", src], capture_output=True, text=True, timeout=zaman,
                           encoding="utf-8", errors="replace", env={"PYTHONIOENCODING": "utf-8", "SYSTEMROOT": os.environ.get("SYSTEMROOT", "")})
    except subprocess.TimeoutExpired:
        return None, "Hata: süre aşıldı."
    if r.returncode != 0:
        son = (r.stderr.strip().splitlines() or ["hata"])[-1]
        return False, "Hata: " + son[:200]
    out = r.stdout.strip()
    return True, (out[:600] if out else "(çıktı yok)")


def kod(src, zaman=3):
    s1 = _temizle_kod(src, virgul_duzelt=False)
    ok, res = _calistir_py(s1, zaman=zaman)
    if ok is False and re.search(r"\d,\d", s1):
        s2 = _temizle_kod(src, virgul_duzelt=True)
        if s2 != s1:
            ok2, res2 = _calistir_py(s2, zaman=zaman)
            if ok2 is True:
                return res2
    return res


def bicim_ara(sonuclar):
    """[(başlık, metin)] -> sonuç metni (eğitimde ve kullanımda aynı biçim)"""
    if not sonuclar:
        return "Sonuç bulunamadı."
    return "\n".join(f"[{i}] {b}: {m}" for i, (b, m) in enumerate(sonuclar, 1))


def _istek(params):
    url = "https://tr.wikipedia.org/w/api.php?" + urllib.parse.urlencode({**params, "format": "json"})
    req = urllib.request.Request(url, headers={"User-Agent": "trenet-arac/0.1"})
    with urllib.request.urlopen(req, timeout=8) as f:
        return json.load(f)


def ara(sorgu, n=2):
    try:
        s = _istek({"action": "query", "list": "search", "srsearch": sorgu, "srlimit": n})
        basliklar = [x["title"] for x in s["query"]["search"]]
        if not basliklar:
            return bicim_ara([])
        e = _istek({"action": "query", "prop": "extracts", "exintro": 1, "explaintext": 1, "exsentences": 2, "titles": "|".join(basliklar)})
        metin = {p["title"]: re.sub(r"\s+", " ", p.get("extract", "")).strip() for p in e["query"]["pages"].values()}
        return bicim_ara([(b, metin.get(b, "")[:220]) for b in basliklar if metin.get(b)])
    except Exception:  # noqa: BLE001
        return "Hata: arama yapılamadı."


def rastgele(tanim, rng=random):
    t = tanim.strip().lower()
    if t.startswith("zar"):
        n = int(re.findall(r"\d+", t)[0]) if re.findall(r"\d+", t) else 1
        z = [rng.randint(1, 6) for _ in range(max(1, min(n, 10)))]
        return ", ".join(map(str, z)) + (f" (toplam {sum(z)})" if len(z) > 1 else "")
    if "tura" in t:
        return rng.choice(["yazı", "tura"])
    if t.startswith("sayı"):
        a = list(map(int, re.findall(r"-?\d+", t)))
        a, b = (a + [1, 100])[:2] if len(a) >= 2 else (1, a[0] if a else 100)
        return str(rng.randint(min(a, b), max(a, b)))
    if t.startswith("seç"):
        sec = [x.strip() for x in tanim.split(":", 1)[-1].split("|") if x.strip()]
        return rng.choice(sec) if sec else "Hata: seçenek yok."
    return "Hata: tanım anlaşılmadı."


def calistir(ad, icerik):
    if os.environ.get("TRENET_ARAC", "1") == "0":
        return None   # araçsız ölçüm: sonuç verilmez, model kendisi devam eder
    return {"kod": kod, "ara": ara, "rastgele": rastgele}[ad](icerik)
