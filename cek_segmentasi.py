import os
import sys
import cv2
import numpy as np
from fitur import segmentasi, ekstrak

DEFAULT = ['dataset/plastik/besar (9).jpg',
           'dataset/plastik/sedang (5).jpg',
           'dataset/kaca/kecil (3).jpg']

os.makedirs('cek_segmentasi', exist_ok=True)
for path in (sys.argv[1:] or DEFAULT):
    asli = cv2.imread(path)
    if asli is None:
        print('Tidak ditemukan:', path)
        continue
    img = cv2.resize(asli, (300, 300))
    mask, c = segmentasi(img)
    if mask is None:
        print(path, '-> segmentasi gagal (tidak ada kontur)')
        continue
    overlay = img.copy()
    cv2.drawContours(overlay, [c], -1, (0, 0, 255), 2)
    panel = np.hstack([img, cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR), overlay])
    nama = path.replace('/', '_').replace('\\', '_').replace(' ', '')
    out = os.path.join('cek_segmentasi', os.path.splitext(nama)[0] + '.png')
    cv2.imwrite(out, panel)
    f = ekstrak(asli)
    if f is None:
        print(path, '-> DITOLAK oleh filter luas objek | simpan:', out)
    else:
        print(f"{path} | Area={f['Area']:.0f} ({f['Area'] / 900:.1f}% bingkai) | "
              f"Mean_S={f['Mean_S']:.1f} Mean_V={f['Mean_V']:.1f} | simpan: {out}")