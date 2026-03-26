import os
import torch
import torch.nn as nn
import torch.optim as optim
from data_loader import loader_olustur
from model import SinirAgi


def dogruluk(cikti, etiket):
    tahmin = cikti.argmax(dim=1)
    return (tahmin == etiket).float().mean().item()


def egit(model, loader, kayip_fn, optimizer, cihaz):
    model.train()
    toplam_kayip, toplam_dogru = 0.0, 0.0
    for X, y in loader:
        X, y = X.to(cihaz), y.to(cihaz)
        optimizer.zero_grad()
        cikti = model(X)
        kayip = kayip_fn(cikti, y)
        kayip.backward()
        optimizer.step()
        toplam_kayip += kayip.item()
        toplam_dogru += dogruluk(cikti, y)
    n = len(loader)
    return toplam_kayip / n, toplam_dogru / n


def degerlendir(model, loader, kayip_fn, cihaz):
    model.eval()
    toplam_kayip, toplam_dogru = 0.0, 0.0
    with torch.no_grad():
        for X, y in loader:
            X, y = X.to(cihaz), y.to(cihaz)
            cikti = model(X)
            toplam_kayip += kayip_fn(cikti, y).item()
            toplam_dogru += dogruluk(cikti, y)
    n = len(loader)
    return toplam_kayip / n, toplam_dogru / n


def main():
    cihaz = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Cihaz: {cihaz}")

    kok = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    veri_yolu = os.path.join(kok, "data")

    egitim_loader, test_loader = loader_olustur(veri_yolu, batch_size=128)

    model = SinirAgi().to(cihaz)
    kayip_fn = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(1, 11):
        tr_kayip, tr_dogru = egit(model, egitim_loader, kayip_fn, optimizer, cihaz)
        print(f"Epoch {epoch:2d}/10  Kayip: {tr_kayip:.4f}  Dogruluk: %{tr_dogru*100:.2f}")

    test_kayip, test_dogru = degerlendir(model, test_loader, kayip_fn, cihaz)
    print(f"\nTest Kayip: {test_kayip:.4f}  Test Dogruluk: %{test_dogru*100:.2f}")


if __name__ == "__main__":
    main()
