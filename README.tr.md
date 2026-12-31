# Swatch · Çok modlu moda arama motoru

[English](README.md) · [Deney defteri](notebooks/cbir_prod_colab_t4.ipynb) · [Ölçümler](benchmarks/benchmark_summary.json)

Fotoğraf yükleyerek veya İngilizce bir tarif yazarak katalogda benzer ürünleri bul. Sonuçlardan birine tıklayıp **Benzerlerini bul** seçeneğiyle yeni arama yapabilirsin. Arayüzün dili sağ üstten değişir. Fotoğraf seçiliyken İngilizce bir detay yazıp tekrar ara. Örneğin mavi bir ayakkabıya “red sneakers” ekle. Renk menüsünden seçim yaparsan ilk eşleşmenin ürün türü korunur. Metin aramasına dönmek için küçük fotoğrafı kaldır.

![Arama ekranı ve beş örnek çizim](docs/assets/search.png)

## Kurulum

[uv](https://docs.astral.sh/uv/) kuruluysa proje kökünde:

```sh
uv sync --locked
uv run python scripts/build_demo.py
uv run uvicorn api.app:app --port 8000
```

[Arayüzü aç](http://localhost:8000) · [API belgeleri](http://localhost:8000/docs)

İlk kurulum model ve tokenizer dosyalarını indirir. Bir sonraki açılışta son komut yeterlidir. GPU veya Kaggle hesabı gerekmez. Docker için:

```sh
docker build -t swatch-search .
docker run --rm -p 127.0.0.1:8000:8000 -v swatch-cache:/home/search/.cache/huggingface swatch-search
```

## Demo ile deney arasındaki fark

Repoda bulunan **25 özgün çizim** gerçek modelle aranır. Bu küçük katalogda fotoğraf eşikleri kullanılmaz. Araştırma sonuçları ise Myntra kaynaklı **12.000 ürünün** 10.000 galeri, 1.000 doğrulama ve 1.000 test olarak ayrıldığı önceki deneyden gelir. Ürün fotoğrafları repoya dahil değildir.

![Dört modelin görsel arama başarısı](docs/assets/benchmark.svg)

- ResNet-18 ile 0,4549 olan graded nDCG@10, FashionSigLIP ile **0,5630** oldu. Göreli artış %23,8. Yalnızca kategori eşleşmesinde SigLIP 2 önde.
- 343 İngilizce şablon sorgusunda FashionSigLIP mAP@10 **0,4277**. Gerçek kullanıcı veya Türkçe arama başarısı ölçülmedi.
- Hibrit model doğrulamada kazanç sağlamadı. INT8 daha hızlıydı ama referans vektörlere benzerlik sınırını karşılamadı. Serviste PyTorch CPU ve FAISS FlatIP kullanılıyor.
- Benzerlik puanı kesinlik yüzdesi değildir. Gerçek katalogdaki düşük benzerlik uyarısı da ürünün kesinlikle bulunmadığı anlamına gelmez.

Bu skorlar tek girdili aramaya aittir. Fotoğraf + metin için [ayrı bir kullanım kontrolü](docs/reproduction.md#photo-refinement-check) var.

[Ölçüm ayrıntıları ve gerçek kataloğu bağlama](docs/reproduction.md) · [Katkı rehberi](CONTRIBUTING.md)

`uv run pytest -q` çevrimdışı testleri, `uv run python verify_api.py` gerçek model ve seçilen katalogla entegrasyon kontrolünü çalıştırır.
