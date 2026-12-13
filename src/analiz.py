import csv
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

from common import (CKPT, HATALI_ETIKET, MEAN, REPORTS_DIR, STD, UNet,
                    get_device, load_pair, metrik, split_names)


def kayip_grafigi():
    with open(os.path.join(REPORTS_DIR, 'egitim_gecmisi.csv')) as f:
        satirlar = list(csv.DictReader(f))

    ep = [int(r['epoch']) for r in satirlar]
    tr = [float(r['train']) for r in satirlar]
    va = [float(r['val']) for r in satirlar]
    lr = [float(r['lr']) for r in satirlar]

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4))

    a1.plot(ep, tr, label='Eğitim')
    a1.plot(ep, va, label='Doğrulama')
    a1.set_xlabel('Epoch')
    a1.set_ylabel('Kayıp (BCE + Dice)')
    a1.set_title('Kayıp eğrisi')
    a1.legend()
    a1.grid(alpha=0.3)

    a2.semilogy(ep, lr)
    a2.set_xlabel('Epoch')
    a2.set_ylabel('Öğrenme oranı (log)')
    a2.set_title('Öğrenme oranı')
    a2.grid(alpha=0.3)

    fig.tight_layout()
    yol = os.path.join(REPORTS_DIR, 'kayip_egrisi.png')
    fig.savefig(yol, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print('Kaydedildi:', yol)


def tahmin_et(model, device, ad):
    img, tri = load_pair(ad)
    x = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
    with torch.no_grad():
        pred = (torch.sigmoid(model(x)) > 0.5).float()[0, 0].cpu().numpy()
    return img, tri, pred


def hata_analizi(model, device, test_names, k=5):
    # Önce tüm test örneklerinin IoU'sunu hesapla (görüntüleri bellekte tutmadan)
    skorlar = []
    for ad in test_names:
        _, tri, pred = tahmin_et(model, device, ad)
        iou, _ = metrik(pred, tri)
        skorlar.append((iou, ad))
    skorlar.sort()

    secilen = [(s, 'En kötü') for s in skorlar[:k]] + [(s, 'En iyi') for s in skorlar[-k:][::-1]]

    fig, eksenler = plt.subplots(len(secilen), 3, figsize=(9, 3 * len(secilen)))
    for satir, ((iou, ad), etiket) in enumerate(secilen):
        img, tri, pred = tahmin_et(model, device, ad)
        gercek = (tri == 1)

        eksenler[satir, 0].imshow(img)
        eksenler[satir, 0].set_title(f'{etiket}: {ad}\nIoU = {iou:.3f}', fontsize=9)
        eksenler[satir, 1].imshow(gercek, cmap='gray')
        eksenler[satir, 1].set_title('Gerçek maske', fontsize=9)
        eksenler[satir, 2].imshow(pred, cmap='gray')
        eksenler[satir, 2].set_title('Tahmin', fontsize=9)
        for a in eksenler[satir]:
            a.axis('off')

    fig.tight_layout()
    yol = os.path.join(REPORTS_DIR, 'hata_analizi.png')
    fig.savefig(yol, dpi=120, bbox_inches='tight')
    plt.close(fig)
    print('Kaydedildi:', yol)


def main():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    kayip_grafigi()

    device = get_device()
    _, _, test_names = split_names()
    test_names = [n for n in test_names if n not in HATALI_ETIKET]

    model = UNet(pretrained=False).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()

    hata_analizi(model, device, test_names)


if __name__ == '__main__':
    main()