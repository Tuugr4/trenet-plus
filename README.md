# trenet+

Sıfırdan geliştirdiğim ~110M parametreli Türkçe küçük dil modeli.

Ağırlıklar Hugging Face'te: https://huggingface.co/Tugrases/trenet-plus-v3.5

Tek ekran kartıyla "110M civarında bir Türkçe model günlük sohbette, basit akıl yürütmede ve gerektiğinde araç (`<|kod|>`, `<|ara|>`, `<|rastgele|>`) kullanmada nereye kadar gider?" diye denedim. Büyük modellerle yarışma iddiası yok, arada uydurabiliyor — ciddi işlerde kullanmayın.

## Nasıl çalıştırılır

```bash
git clone https://github.com/Tuugr4/trenet-plus.git
cd trenet-plus
pip install -r requirements.txt
python chat.py
```

İlk çalıştırmada `model.safetensors` ağırlığını Hugging Face'ten otomatik indirir. Ekran kartı yoksa CPU'da da açılır.

Sohbet içi komutlar: `/yeni`, `/sicaklik 0.3`, `/dusun`, `/arac`, `/cik`

İsteğe bağlı bayraklar: `--dusun` (düşünmeyi zorunlu açar), `--aracsiz` (araçları kapatır), `--no-calculator` (hesaplayıcıyı kapatır).

## Kısaca

- **Boyut:** 109.2M çıkarım / 115.2M toplam parametre (20 katman, `dim=640`, 10 head, `vocab=8256`)
- **Bağlam:** 4096 token (RoPE 8192)
- **Yapı:** `TrenetPlus` — MLA tarzı düşük-rank KV (`kv_rank=160`), `short_conv=4`, `val_residual`, `embed_skip`, `out_gate`, `SwiGLU`
- **Araçlar:** Python sandbox (`<|kod|>`), Vikipedi araması (`<|ara|>`), rastgele (`<|rastgele|>`) ve isteğe bağlı `<|think|>`

## Eğitim notları

- **Toplam bütçe:** Yaklaşık **3.5 milyar token** (ön eğitim + 4096 bağlam uzatma + sohbet/araç SFT + DPO + ağırlık harmanlama/soup).
- **Ön eğitim hızı (115.2M `TrenetPlus`, `bf16`):**
  - **A100 80GB:** **~100K tok/s** (~132 TFLOPS, ~59.8 GB VRAM)
  - **RTX 5070 Ti 16GB:** **~36K tok/s** (~48 TFLOPS, ~10.3 GB VRAM)
- **Yaklaşık veri karışımı (izafi):**
  - **Ön eğitim (~3.25B token):** Ağırlıklı temizlenmiş Türkçe web ve Vikipedi/ansiklopedi metinleri, kitap/makale, temel kod ve matematik.
  - **SFT + DPO (~200M+ token):** Günlük Türkçe sohbet, çok turlu bağlam ve talimat takibi, kısa düşünme (`<|think|>`), araç kullanımı (`<|kod|>`, `<|ara|>`, `<|rastgele|>`), küçük bir İngilizce oranı (~%4–5) ve tercih optimizasyonu (DPO).

**Ön eğitim kayıp özeti (~3.07B token):**

| Adım | Token | `lm_loss` |
|---:|---:|---:|
| 500 | ~0.07B | 2.672 |
| 2.000 | ~0.26B | 2.520 |
| 6.000 | ~0.79B | 2.031 |
| 12.000 | ~1.57B | 1.908 |
| 18.000 | ~2.36B | 1.809 |
| 23.387 | ~3.07B | **1.735** |

Kendi ekran kartında mimarinin sentetik hızını ve VRAM kullanımını ölçmek için:

```bash
python bench_train.py
```

Birim testlerini çalıştırmak için:

```bash
pytest tests/
```

## Açık Türkçe benchmarklar (0-shot)

Sonuçları kendi makinenizde doğrulamak için:

```bash
pip install datasets
python eval/public_bench.py
```

| Test | Soru | Şans | v1.5 (25M) | v2.5 (55M) | **v3.5 (110M)** |
|---|---:|---:|---:|---:|---:|
| XCOPA-TR | 500 | %50.0 | %54.4 | %57.2 | **%58.2** |
| HellaSwag-TR | 1.997 | %25.0 | %25.4 | %29.1 | **%29.1** |
| WinoGrande-TR | 1.266 | %50.0 | %49.5 | %48.7 | %48.1 |
| ARC-Challenge-TR | 1.172 | %25.0 | %24.3 | %26.2 | **%27.6** |
| Belebele-TR | 900 | %25.0 | %30.3 | %30.3 | **%31.6** |
| TurkishMMLU | 900 | %20.0 | %18.3 | %19.3 | **%20.2** |
| **Ortalama** | **6.735** | **%32.5** | %33.7 | %35.1 | **%35.8** |
| GSM8K-TR *(araç+düşünme)* | 56 | %0.0 | %0.0 | %1.6 | **%7.1** |

## Katkıda bulunmak isteyenler

Geliştirmek ya da denemek isteyenler repoyu fork'layıp yeni bir branch üzerinde değişiklik yapıp PR bırakabilir. Mimari iyileştirmeleri, araç eklemeleri veya çıkarım hızlandırmaları hepsi olur.

## Lisans

Apache-2.0 ([LICENSE](LICENSE))
