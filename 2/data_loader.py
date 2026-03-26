import os
import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset


SINIF_ISIMLERI = [
    "ucak", "araba", "kus", "kedi", "geyik",
    "kopek", "kurbaga", "at", "gemi", "kamyon"
]


def _batch_oku(dosya_yolu):
    with open(dosya_yolu, "rb") as f:
        d = pickle.load(f, encoding="bytes")
    return d[b"data"], np.array(d[b"labels"], dtype=np.int64)


def cifar10_yukle(data_dir):
    klasor = os.path.join(data_dir, "cifar-10-batches-py")

    train_x, train_y = [], []
    for i in range(1, 6):
        X, y = _batch_oku(os.path.join(klasor, f"data_batch_{i}"))
        train_x.append(X)
        train_y.append(y)

    X_train = np.concatenate(train_x).astype(np.float32) / 255.0
    y_train = np.concatenate(train_y)

    X_test, y_test = _batch_oku(os.path.join(klasor, "test_batch"))
    X_test = X_test.astype(np.float32) / 255.0

    return X_train, y_train, X_test, y_test


def loader_olustur(data_dir, batch_size=128):
    X_train, y_train, X_test, y_test = cifar10_yukle(data_dir)

    egitim_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    test_ds = TensorDataset(torch.tensor(X_test), torch.tensor(y_test))

    egitim_loader = DataLoader(egitim_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return egitim_loader, test_loader
