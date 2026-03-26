import numpy as np


class KNN:
    def __init__(self, k=5):
        self.k = k
        self.X = None
        self.y = None

    def egit(self, X, y):
        self.X = X
        self.y = y

    def tahmin_et(self, X_test):
        sonuclar = []
        for ornek in X_test:
            uzakliklar = np.sqrt(np.sum((self.X - ornek) ** 2, axis=1))
            en_yakin = np.argsort(uzakliklar)[:self.k]
            etiketler = self.y[en_yakin]
            tahmin = np.bincount(etiketler).argmax()
            sonuclar.append(tahmin)
        return np.array(sonuclar)
