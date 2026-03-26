import os
import numpy as np
from data_loader import veri_yukle
from knn import KNN


def main():
    kok = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    veri_yolu = os.path.join(kok, "data")

    X_train, y_train, X_test, y_test = veri_yukle(veri_yolu)
    print(f"Egitim: {X_train.shape} | Test: {X_test.shape}")

    for k in [1, 3, 5, 7, 9]:
        model = KNN(k=k)
        model.egit(X_train, y_train)
        tahminler = model.tahmin_et(X_test)
        dogru = np.mean(tahminler == y_test)
        print(f"k={k}  Dogruluk: %{dogru * 100:.2f}")


if __name__ == "__main__":
    main()
