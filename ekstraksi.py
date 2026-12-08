import os
import cv2
import numpy as np
import pandas as pd
from fitur import ekstrak, FITUR

base_dir = 'dataset'
categories = ['plastik', 'kaca']
nama_kelas = {0: 'Plastik', 1: 'Kaca'}
rows = []


def rotate_image(image, angle):
    h, w = image.shape[:2]
    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(image, M, (w, h), borderValue=(255, 255, 255))


# Augmentasi: foto asli + 5 variasi (nama variasi disimpan agar mudah ditelusuri)
AUGMENTASI = {
    'asli': lambda im: im,
    'flip': lambda im: cv2.flip(im, 1),
    'rot+5': lambda im: rotate_image(im, 5),
    'rot-5': lambda im: rotate_image(im, -5),
    'terang': lambda im: cv2.add(im, np.full(im.shape, 15, dtype=im.dtype)),
    'gelap': lambda im: cv2.subtract(im, np.full(im.shape, 15, dtype=im.dtype)),
}

gagal = []
for label_idx, category in enumerate(categories):
    folder = os.path.join(base_dir, category)
    if not os.path.exists(folder):
        print(f"Folder {folder} tidak ditemukan!")
        continue
    for filename in sorted(os.listdir(folder)):
        img = cv2.imread(os.path.join(folder, filename))
        if img is None:
            continue
        for nama_aug, fn in AUGMENTASI.items():
            f = ekstrak(fn(img))
            if f is None:
                gagal.append((category, filename, nama_aug))
                continue
            f.update(Label=label_idx, Nama_Kelas=nama_kelas[label_idx],
                     Sumber=f"{category}/{filename}", Augmentasi=nama_aug)
            rows.append(f)

df = pd.DataFrame(rows, columns=FITUR + ['Label', 'Nama_Kelas', 'Sumber', 'Augmentasi'])
df = df.drop_duplicates(subset=FITUR + ['Label'])   # buang baris identik (mis. flip pada gambar simetris)
df.to_csv('dataset_botol.csv', index=False)

print(f"Selesai! {len(df)} baris disimpan ke dataset_botol.csv")
print("Jumlah baris per kelas:\n", df['Nama_Kelas'].value_counts())
print("Jumlah FOTO asli per kelas:\n", df.groupby('Nama_Kelas')['Sumber'].nunique())
if gagal:
    print(f"Peringatan: {len(gagal)} gambar gagal disegmentasi, contoh:", gagal[:5])
