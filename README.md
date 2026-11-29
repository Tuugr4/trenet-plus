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

- **Boyut:** ~110M parametre (çıkarım: 109.2M)
- **Bağlam:** 4096 token
- **Yapı:** Gated DeltaNet + Attention hibrit `TrenetPlus` (SwiGLU, RoPE, factorized embedding)
- **Araçlar:** Python sandbox (`<|kod|>`), Vikipedi araması (`<|ara|>`), rastgele (`<|rastgele|>`) ve isteğe bağlı `<|think|>`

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
