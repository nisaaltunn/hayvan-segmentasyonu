# 🐱🐶 Hayvan Segmentasyonu – U-Net

Bu proje, kedi ve köpek görüntülerinde ön planı arka plandan ayırmak amacıyla geliştirilmiş derin öğrenme tabanlı bir görüntü segmentasyonu uygulamasıdır.

Proje kapsamında ResNet34 encoder kullanan U-Net mimarisi ile ikili görüntü segmentasyonu gerçekleştirilmiştir.

## 🚀 Özellikler

- Kedi ve köpek görüntülerinde otomatik segmentasyon.
- ResNet34 tabanlı U-Net mimarisi.
- Önceden eğitilmiş model ağırlıkları ile tahmin.
- Görüntü, tahmin maskesi ve bindirme sonuçlarını görüntüleme.
- Arka planı kaldırılmış PNG çıktısı oluşturma ve indirme.
- Streamlit tabanlı kullanıcı arayüzü.
- CPU, CUDA ve Apple Silicon MPS desteği.

## 🧠 Kullanılan Teknolojiler

- Python
- PyTorch
- Torchvision
- NumPy
- Pillow
- Scikit-learn
- OpenCV
- Streamlit

## 📁 Proje Yapısı

```text
hayvan-segmentasyonu/
│
├── checkpoints/
│   └── best_model.pth
│
├── reports/
│   └── egitim_gecmisi.csv
│
├── src/
│   ├── common.py
│   ├── train.py
│   ├── evaluate.py
│   └── demo.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Kurulum

Projeyi bilgisayarınıza klonlayın:

```bash
git clone https://github.com/nisaaltunn/hayvan-segmentasyonu.git
```

Proje klasörüne girin:

```bash
cd hayvan-segmentasyonu
```

Sanal ortam oluşturun:

```bash
python -m venv .venv
```

Sanal ortamı etkinleştirin:

**macOS / Linux:**

```bash
source .venv/bin/activate
```

**Windows:**

```bash
.venv\Scripts\activate
```

Gerekli kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

## ▶️ Uygulamayı Çalıştırma

Streamlit uygulamasını başlatın:

```bash
streamlit run src/demo.py
```

Tarayıcıda açılan arayüz üzerinden bir kedi veya köpek fotoğrafı yükleyebilirsiniz.

Uygulama aşağıdaki çıktıları sunar:

1. Giriş görüntüsü
2. Tahmin edilen segmentasyon maskesi
3. Görüntü ve maske bindirmesi
4. Arka planı kaldırılmış görüntü (PNG)

## 📦 Eğitilmiş Model

Projenin eğitilmiş model ağırlıkları `checkpoints/best_model.pth` dosyasında bulunmaktadır.

Model ağırlıkları hazır olarak sunulduğu için yalnızca tahmin yapmak isteyen kullanıcıların modeli yeniden eğitmesine gerek yoktur.

## 📊 Eğitim Geçmişi

Eğitim sürecine ait kayıtlar `reports/egitim_gecmisi.csv` dosyasında bulunmaktadır.

