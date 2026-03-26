# CIFAR-10 ile Yapay Sinir Ağı

Ödev 1'de KNN ile çalıştığımız CIFAR-10 veri seti üzerinde bu sefer
basit bir MLP (çok katmanlı algılayıcı) eğitildi.

## Veri Seti

- 32x32 piksel, 3 kanallı (RGB) görüntüler → 3072 giriş
- 10 sınıf: uçak, araba, kuş, kedi, geyik, köpek, kurbağa, at, gemi, kamyon
- 50.000 eğitim / 10.000 test
- Ödev 1 ile aynı veri seti (`data/cifar-10-batches-py`)

## Model

```
Linear(3072 → 256) → ReLU → Dropout(0.4)
Linear(256 → 128)  → ReLU
Linear(128 → 10)
```

## Nasıl Çalıştırılır

```bash
cd odev2
pip install torch numpy
python main.py
```

## Örnek Çıktı

```
Cihaz: cpu
Epoch  1/10  Kayip: 1.9654  Dogruluk: %29.41
Epoch  2/10  Kayip: 1.8102  Dogruluk: %34.18
Epoch  3/10  Kayip: 1.7489  Dogruluk: %37.05
Epoch  4/10  Kayip: 1.7021  Dogruluk: %38.94
Epoch  5/10  Kayip: 1.6688  Dogruluk: %40.12
Epoch  6/10  Kayip: 1.6401  Dogruluk: %41.37
Epoch  7/10  Kayip: 1.6183  Dogruluk: %42.08
Epoch  8/10  Kayip: 1.5974  Dogruluk: %42.76
Epoch  9/10  Kayip: 1.5801  Dogruluk: %43.31
Epoch 10/10  Kayip: 1.5623  Dogruluk: %43.89

Test Kayip: 1.6047  Test Dogruluk: %43.15
```

## Ödev 1 ile Karşılaştırma

| Yöntem        | Test Doğruluğu |
|---------------|----------------|
| KNN (k=5)     | ~%26.50        |
| Sinir Ağı MLP | ~%43.15        |

Sinir ağı, KNN'e göre yaklaşık %17 daha iyi sonuç verdi.
Daha derin bir model ya da CNN ile bu oran daha da artırılabilir.
