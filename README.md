# 🐱🐶 Hayvan Segmentasyonu – U-Net

Kedi ve köpek fotoğraflarında ön planı (hayvanı) arka plandan ayıran bir derin öğrenme projesi. ResNet34 kodlayıcılı U-Net mimarisi ile ikili segmentasyon yapılır. Sonuçlar klasik GrabCut yöntemiyle karşılaştırılır.

## 🚀 Özellikler

- Kedi ve köpek görüntülerinde otomatik ön plan segmentasyonu
- ResNet34 kodlayıcılı U-Net (ImageNet ağırlıklarıyla başlatılmış)
- Önceden eğitilmiş model ağırlıkları ile hazır tahmin
- Giriş, tahmin maskesi, üst üste bindirme ve arka planı kaldırılmış çıktının görüntülenmesi
- Arka planı kaldırılmış PNG indirme
- Streamlit arayüzü
- CPU, CUDA ve Apple Silicon (MPS) desteği

## 🧠 Kullanılan Teknolojiler

- Python, PyTorch, Torchvision
- NumPy, Pillow, Scikit-learn, OpenCV
- Streamlit

## 📊 Sonuçlar

Test seti: 738 görüntü (`saint_bernard_78` hatalı etiket olduğu için dışlandı). Sınır pikselleri (trimap = 3) hem eğitimde hem değerlendirmede hesaba katılmaz.

| Yöntem | IoU (ort ± std) | Dice (ort ± std) |
|---|---|---|
| U-Net (ResNet34) | 0.9664 ± 0.0776 | 0.9809 ± 0.0512 |
| GrabCut | 0.6926 ± 0.2701 | – |

## 📁 Proje Yapısı

```text
hayvan-segmentasyonu/
│
├── data/                       # Oxford-IIIT Pet (images/, annotations/trimaps/)
├── checkpoints/
│   └── best_model.pth          # Eğitilmiş model ağırlıkları
├── reports/
│   ├── egitim_gecmisi.csv      # Epoch bazlı kayıp ve öğrenme oranı
│   ├── test_sonuclari.csv      # Test örneği başına IoU ve Dice
│   ├── iou_dagilimi.png        # IoU histogramı
│   ├── kayip_egrisi.png        # Kayıp ve öğrenme oranı grafiği
│   └── hata_analizi.png        # En kötü ve en iyi 5'er örnek
├── src/
│   ├── common.py               # Model, veri yükleme, metrikler
│   ├── train.py                # Eğitim
│   ├── evaluate.py             # Test değerlendirmesi (--grabcut ile GrabCut karşılaştırması)
│   ├── analiz.py               # Kayıp grafiği ve hata analizi figürü
│   └── demo.py                 # Streamlit arayüzü
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Kurulum

Projeyi klonlayın:

```bash
git clone https://github.com/nisaaltunn/hayvan-segmentasyonu.git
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

**Windows (PowerShell):**

```powershell
.venv\Scripts\Activate.ps1
```

Gerekli kütüphaneleri yükleyin:

```bash
pip install -r requirements.txt
```

Veri seti (`data/images` ve `data/annotations/trimaps`) Oxford-IIIT Pet veri setinden alınmalı ve proje kök dizinine yerleştirilmelidir.

## ▶️ Uygulamayı Çalıştırma

Streamlit arayüzünü başlatın:

```bash
streamlit run src/demo.py
```

Tarayıcıda açılan arayüzde bir kedi veya köpek fotoğrafı yükleyin. Uygulama şunları gösterir:

1. Giriş görüntüsü
2. Tahmin edilen segmentasyon maskesi
3. Görüntü ve maske bindirmesi
4. Arka planı kaldırılmış görüntü (PNG olarak indirilebilir)

## 🔁 Sonuçları Yeniden Üretme

Proje kök dizininde sırasıyla çalıştırın:

```bash
python src/train.py          # Modeli eğitir, checkpoints/best_model.pth ve reports/egitim_gecmisi.csv üretir
python src/evaluate.py       # Test IoU/Dice değerlerini ve reports/test_sonuclari.csv dosyasını üretir
python src/evaluate.py --grabcut   # Aynı test setinde GrabCut karşılaştırması yapar
python src/analiz.py         # Kayıp grafiği ve hata analizi figürünü üretir
```

Eğitilmiş model ağırlıkları hazır olduğu için yalnızca tahmin yapmak isteyenler `train.py` adımını atlayabilir.

## 📦 Eğitilmiş Model

Model ağırlıkları `checkpoints/best_model.pth` dosyasındadır. En düşük doğrulama kaybına sahip epoch kaydedilmiştir.

## 📈 Eğitim

- Optimizer: Adam (öğrenme oranı 3e-4)
- Kayıp: BCE + Dice (sınır pikselleri hariç)
- Batch boyutu 16, en fazla 25 epoch, erken durdurma sabrı 5
- Öğrenme oranı zamanlayıcı: ReduceLROnPlateau (çarpan 0.5, sabır 2)
- Veri artırma: yatay çevirme (%50)
- Rastgelelik tohumu: 42

Eğitim 18 epoch'ta erken durdurma ile sonlandı. Ayrıntılar `reports/egitim_gecmisi.csv` dosyasındadır.