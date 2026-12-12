import io
import os
import sys

import numpy as np
import streamlit as st
import torch
from PIL import Image

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from common import CKPT, IMG_SIZE, MEAN, STD, UNet, get_device  # noqa: E402

st.set_page_config(page_title='Hayvan Segmentasyonu', layout='wide')
st.title('Kedi / Köpek Segmentasyonu (U-Net)')


@st.cache_resource
def model_yukle():
    device = get_device()
    m = UNet(pretrained=False).to(device)
    m.load_state_dict(torch.load(CKPT, map_location=device))
    m.eval()
    return m, device


model, device = model_yukle()
yuklenen = st.file_uploader('Bir kedi veya köpek fotoğrafı yükleyin', type=['jpg', 'jpeg', 'png'])

if yuklenen:
    orijinal = Image.open(yuklenen).convert('RGB')
    img = np.asarray(orijinal.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR), dtype=np.float32) / 255.0
    x = torch.from_numpy(((img - MEAN) / STD).transpose(2, 0, 1).copy()).unsqueeze(0).to(device)
    with torch.no_grad():
        maske = (torch.sigmoid(model(x)) > 0.5).float()[0, 0].cpu().numpy()

    if maske.sum() == 0:
        st.warning('Bu görüntüde kedi veya köpek tespit edilemedi.')

    goruntu = (img * 255).astype(np.uint8)
    ust = goruntu.astype(np.float32)
    ust[maske == 1] = 0.5 * ust[maske == 1] + 0.5 * np.array([255, 0, 0])
    ust = ust.astype(np.uint8)

    # Arka planı kaldırma: maskeyi orijinal boyuta büyütüp alfa kanalı olarak kullan
    maske_buyuk = Image.fromarray((maske * 255).astype(np.uint8)).resize(orijinal.size, Image.BILINEAR)
    rgba = np.dstack([np.asarray(orijinal), np.asarray(maske_buyuk)]).astype(np.uint8)
    kesim = Image.fromarray(rgba)
    buf = io.BytesIO()
    kesim.save(buf, format='PNG')

    c1, c2, c3, c4 = st.columns(4)
    c1.image(goruntu, caption='Giriş')
    c2.image((maske * 255).astype(np.uint8), caption='Tahmin maskesi')
    c3.image(ust, caption='Üst üste bindirme')
    c4.image(rgba, caption='Arka planı kaldırılmış')
    c4.download_button('PNG olarak indir', buf.getvalue(),
                       file_name='arka_plansiz.png', mime='image/png')

    st.caption(f'Cihaz: {device} | Model girişi {IMG_SIZE}x{IMG_SIZE}, kesim orijinal boyutta.')