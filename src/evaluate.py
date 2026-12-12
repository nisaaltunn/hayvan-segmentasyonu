import argparse
import csv
import os

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
from tqdm import tqdm

from common import (CKPT, HATALI_ETIKET, MEAN, REPORTS_DIR, STD, UNet,
                    get_device, load_pair, metrik, split_names)


def grabcut(img_float):
    img_u8 = (img_float * 255).round().astype(np.uint8)
    img_bgr = cv2.cvtColor(img_u8, cv2.COLOR_RGB2BGR)
    h, w = img_u8.shape[:2]
    mask = np.zeros((h, w), np.uint8)
    rect = (int(w * 0.05), int(h * 0.05), int(w * 0.9), int(h * 0.9))
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(img_bgr, mask, rect, bgd, fgd, 5, cv2.GC_INIT_WITH_RECT)
    return np.where((mask == 1) | (mask == 3), 1, 0).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--grabcut', action='store_true', help='GrabCut karşılaştırmasını da çalıştır')
    args = parser.parse_args()

    device = get_device()
    _, _, test_names = split_names()
    test_names = [n for n in test_names if n not in HATALI_ETIKET]

    model = UNet(pretrained=False).to(device)
    model.load_state_dict(torch.load(CKPT, map_location=device))
    model.eval()

    satirlar = []
    for ad in tqdm(test_names, desc='U-Net'):
        img, tri = load_pair(ad)
        x = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
        with torch.no_grad():
            pred = (torch.sigmoid(model(x)) > 0.5).float()[0, 0].cpu().numpy()
        iou, dice = metrik(pred, tri)
        satirlar.append([ad, iou, dice])

    ious = np.array([s[1] for s in satirlar])
    dices = np.array([s[2] for s in satirlar])
    print(f'\nTest örnek sayısı (temiz): {len(satirlar)}')
    print(f'U-Net IoU : {ious.mean():.4f} ± {ious.std():.4f}')
    print(f'U-Net Dice: {dices.mean():.4f} ± {dices.std():.4f}')

    if args.grabcut:
        gc = []
        for ad in tqdm(test_names, desc='GrabCut'):
            img, tri = load_pair(ad)
            gc.append(metrik(grabcut(img), tri)[0])
        gc = np.array(gc)
        print(f'GrabCut IoU: {gc.mean():.4f} ± {gc.std():.4f}')

    os.makedirs(REPORTS_DIR, exist_ok=True)
    with open(os.path.join(REPORTS_DIR, 'test_sonuclari.csv'), 'w', newline='') as f:
        yazici = csv.writer(f)
        yazici.writerow(['ad', 'iou', 'dice'])
        yazici.writerows(satirlar)

    plt.figure(figsize=(6, 3))
    plt.hist(ious, bins=30, color='steelblue')
    plt.xlabel('Örnek başına IoU')
    plt.ylabel('Örnek sayısı')
    plt.title('U-Net test IoU dağılımı')
    plt.savefig(os.path.join(REPORTS_DIR, 'iou_dagilimi.png'), dpi=120, bbox_inches='tight')
    print('Grafik ve CSV reports/ klasörüne kaydedildi.')


if __name__ == '__main__':
    main()