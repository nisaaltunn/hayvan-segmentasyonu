import glob
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset
from torchvision import models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
IMG_DIR = os.path.join(ROOT, 'data', 'images')
MASK_DIR = os.path.join(ROOT, 'data', 'annotations', 'trimaps')
CKPT_DIR = os.path.join(ROOT, 'checkpoints')
CKPT = os.path.join(CKPT_DIR, 'best_model.pth')
REPORTS_DIR = os.path.join(ROOT, 'reports')
IMG_SIZE = 256
HATALI_ETIKET = {'saint_bernard_78'}  # maskesi tamamen arka plan, değerlendirme dışı

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device():
    if torch.cuda.is_available():
        return 'cuda'
    if torch.backends.mps.is_available():
        return 'mps'
    return 'cpu'


def split_names():
    names = sorted(os.path.splitext(os.path.basename(p))[0]
                   for p in glob.glob(os.path.join(IMG_DIR, '*.jpg')))
    train, tmp = train_test_split(names, test_size=0.2, random_state=42)
    val, test = train_test_split(tmp, test_size=0.5, random_state=42)
    return train, val, test


def load_pair(name):
    img = Image.open(os.path.join(IMG_DIR, name + '.jpg')).convert('RGB')
    img = img.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    tri = Image.open(os.path.join(MASK_DIR, name + '.png')).resize((IMG_SIZE, IMG_SIZE), Image.NEAREST)
    return np.asarray(img, dtype=np.float32) / 255.0, np.asarray(tri, dtype=np.uint8)


class PetDataset(Dataset):
    def __init__(self, names, augment=False):
        self.names, self.augment = names, augment

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        img, tri = load_pair(self.names[i])
        if self.augment and random.random() < 0.5:
            img, tri = img[:, ::-1].copy(), tri[:, ::-1].copy()
        img = (img - MEAN) / STD
        return torch.from_numpy(img.transpose(2, 0, 1).copy()), torch.from_numpy(tri.astype(np.int64))


class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

    def forward(self, x):
        return self.net(x)


class Up(nn.Module):
    def __init__(self, in_ch, skip_ch, out_ch):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_ch, out_ch, 2, stride=2)
        self.conv = DoubleConv(out_ch + skip_ch, out_ch)

    def forward(self, x, skip):
        return self.conv(torch.cat([self.up(x), skip], dim=1))


class UNet(nn.Module):
    def __init__(self, pretrained=True):
        super().__init__()
        weights = models.ResNet34_Weights.IMAGENET1K_V1 if pretrained else None
        r = models.resnet34(weights=weights)
        self.enc0 = nn.Sequential(r.conv1, r.bn1, r.relu)
        self.pool = r.maxpool
        self.enc1, self.enc2, self.enc3, self.enc4 = r.layer1, r.layer2, r.layer3, r.layer4
        self.up4 = Up(512, 256, 256)
        self.up3 = Up(256, 128, 128)
        self.up2 = Up(128, 64, 64)
        self.up1 = Up(64, 64, 32)
        self.head = nn.Sequential(nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
                                  nn.Conv2d(32, 1, 1))

    def forward(self, x):
        s0 = self.enc0(x)
        s1 = self.enc1(self.pool(s0))
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        s4 = self.enc4(s3)
        d = self.up4(s4, s3)
        d = self.up3(d, s2)
        d = self.up2(d, s1)
        d = self.up1(d, s0)
        return self.head(d)


def kayip_hesapla(logit, t):
    fg = (t == 1).float().unsqueeze(1)
    gecerli = (t != 3).float().unsqueeze(1)
    bce = F.binary_cross_entropy_with_logits(logit, fg, reduction='none')
    bce = (bce * gecerli).sum() / gecerli.sum().clamp(min=1)
    p = torch.sigmoid(logit) * gecerli
    inter = (p * fg).sum()
    dice = 1 - (2 * inter + 1) / (p.sum() + fg.sum() + 1)
    return bce + dice


def metrik(pred, tri):
    """pred: 0/1 numpy dizisi, tri: trimap. Sınır pikselleri (3) hariç IoU ve Dice."""
    gecerli = tri != 3
    p = pred.astype(bool) & gecerli
    g = (tri == 1) & gecerli
    inter = (p & g).sum()
    iou = inter / max((p | g).sum(), 1)
    dice = 2 * inter / max(p.sum() + g.sum(), 1)
    return float(iou), float(dice)