import joblib
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

FITUR = ['Mean_S', 'Mean_V', 'Contrast', 'Homogeneity', 'Area', 'Metric']
NAMA = {0: 'Plastik', 1: 'Kaca'}

df = pd.read_csv('dataset_botol.csv')
model = joblib.load('model_svm_botol.pkl')
groups = df['Sumber'].astype('category').cat.codes.values

sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
_, te = next(sgkf.split(df[FITUR], df['Label'], groups))

uji = df.iloc[te].copy()
uji['Prediksi'] = model.predict(uji[FITUR])
salah = uji[uji['Prediksi'] != uji['Label']]

print(f"Sampel uji: {len(uji)} | foto uji: {uji['Sumber'].nunique()} | salah: {len(salah)}\n")
print("Jumlah sampel salah per foto:")
ringkas = (salah.assign(Aktual=salah['Label'].map(NAMA), Prediksi=salah['Prediksi'].map(NAMA))
           .groupby(['Sumber', 'Aktual', 'Prediksi']).size().rename('Jumlah_salah'))
print(ringkas.to_string())
print("\nFoto uji yang SEMUA variannya benar:")
benar = sorted(set(uji['Sumber']) - set(salah['Sumber']))
print('\n'.join(benar))