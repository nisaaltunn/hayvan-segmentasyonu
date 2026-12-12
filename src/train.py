import csv
import os
import time

import torch
from torch.utils.data import DataLoader

from common import (CKPT, CKPT_DIR, REPORTS_DIR, PetDataset, UNet, get_device,
                    kayip_hesapla, set_seed, split_names)

BATCH, EPOCHS, LR, PATIENCE = 16, 25, 3e-4, 5


def bir_epoch(model, dl, device, opt=None):
    egit = opt is not None
    model.train(egit)
    toplam, n = 0.0, 0
    with torch.set_grad_enabled(egit):
        for x, t in dl:
            x, t = x.to(device), t.to(device)
            loss = kayip_hesapla(model(x), t)
            if egit:
                opt.zero_grad()
                loss.backward()
                opt.step()
            toplam += loss.item() * x.size(0)
            n += x.size(0)
    return toplam / n


def main():
    set_seed(42)
    device = get_device()
    print('Cihaz:', device)
    os.makedirs(CKPT_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)

    train_names, val_names, _ = split_names()
    print(f'Eğitim: {len(train_names)} | Doğrulama: {len(val_names)}')

    train_dl = DataLoader(PetDataset(train_names, augment=True), batch_size=BATCH, shuffle=True, num_workers=0)
    val_dl = DataLoader(PetDataset(val_names), batch_size=BATCH, num_workers=0)

    model = UNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=2)

    en_iyi, sabir = float('inf'), 0
    with open(os.path.join(REPORTS_DIR, 'egitim_gecmisi.csv'), 'w', newline='') as f:
        yazici = csv.writer(f)
        yazici.writerow(['epoch', 'train', 'val', 'lr'])
        for ep in range(1, EPOCHS + 1):
            t0 = time.time()
            tr = bir_epoch(model, train_dl, device, opt)
            va = bir_epoch(model, val_dl, device)
            sched.step(va)
            lr = opt.param_groups[0]['lr']
            yazici.writerow([ep, tr, va, lr])
            f.flush()
            print(f'Epoch {ep:02d} | train {tr:.4f} | val {va:.4f} | lr {lr:.1e} | {time.time() - t0:.0f}s')

            if va < en_iyi:
                en_iyi, sabir = va, 0
                torch.save(model.state_dict(), CKPT)
            else:
                sabir += 1
                if sabir >= PATIENCE:
                    print('Erken durdurma: doğrulama kaybı iyileşmedi.')
                    break

    print('En iyi doğrulama kaybı:', round(en_iyi, 4))


if __name__ == '__main__':
    main()