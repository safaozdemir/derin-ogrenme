import torch.nn as nn


class SinirAgi(nn.Module):
    """
    CIFAR-10 icin basit MLP.
    Giris: 32x32x3 = 3072
    Cikis: 10 sinif
    """

    def __init__(self):
        super().__init__()
        self.katmanlar = nn.Sequential(
            nn.Linear(3072, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.katmanlar(x)
