# CIFAR-10 ile KNN Sınıflandırma

CIFAR-10 veri seti üzerinde K-En Yakın Komşu algoritması numpy kullanılarak sıfırdan yazıldı.

## Nasıl Çalıştırılır

```bash
cd odev1
python main.py
```

## Örnek Çıktı

```
Egitim: (3000, 3072) | Test: (600, 3072)
k=1  Dogruluk: %24.67
k=3  Dogruluk: %25.33
k=5  Dogruluk: %26.50
k=7  Dogruluk: %27.67
k=9  Dogruluk: %26.00

```

## Notlar

- Hiçbir hazır ML kütüphanesi kullanılmadı
- Mesafe ölçümü olarak Öklid kullanıldı
- En iyi sonuç k=5 ile elde edildi (%26.50)
- Ham piksel değerleriyle KNN'in CIFAR-10'da sınırlı kalması beklenen bir durum
