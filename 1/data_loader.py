import os
import pickle
import numpy as np


def veri_yukle(data_dir, train_size=3000, test_size=600):
    klasor = os.path.join(data_dir, "cifar-10-batches-py")

    train_data, train_etiket = [], []
    for i in range(1, 4):  # ilk 3 batch yeterli
        dosya = os.path.join(klasor, f"data_batch_{i}")
        with open(dosya, "rb") as f:
            d = pickle.load(f, encoding="bytes")
        train_data.append(d[b"data"])
        train_etiket.extend(d[b"labels"])

    X_train = np.vstack(train_data).astype(np.float32)
    y_train = np.array(train_etiket)

    test_dosya = os.path.join(klasor, "test_batch")
    with open(test_dosya, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    X_test = np.array(d[b"data"], dtype=np.float32)
    y_test = np.array(d[b"labels"])

    return X_train[:train_size], y_train[:train_size], X_test[:test_size], y_test[:test_size]
