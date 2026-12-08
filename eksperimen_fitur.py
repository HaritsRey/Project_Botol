import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, f1_score

SEMUA = ['Mean_S', 'Mean_V', 'Contrast', 'Homogeneity', 'Area', 'Metric']
SUBSET = {
    'Semua 6 fitur': SEMUA,
    'Tanpa Area': [f for f in SEMUA if f != 'Area'],
    'Tanpa Area dan Metric': ['Mean_S', 'Mean_V', 'Contrast', 'Homogeneity'],
    'Warna saja (S, V)': ['Mean_S', 'Mean_V'],
    'Tekstur saja (Contrast, Homogeneity)': ['Contrast', 'Homogeneity'],
    'Warna + Contrast': ['Mean_S', 'Mean_V', 'Contrast'],
    'Warna + Homogeneity': ['Mean_S', 'Mean_V', 'Homogeneity'],
}

df = pd.read_csv('dataset_botol.csv')
y = df['Label']
groups = df['Sumber'].astype('category').cat.codes.values

baris = []
for nama, cols in SUBSET.items():
    acc, f1 = [], []
    for seed in range(10):
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
        pipe = Pipeline([('scaler', StandardScaler()),
                         ('svm', SVC(kernel='rbf', C=10, gamma='scale', class_weight='balanced'))])
        pred = cross_val_predict(pipe, df[cols], y, cv=cv, groups=groups)
        acc.append(accuracy_score(y, pred)); f1.append(f1_score(y, pred, average='macro'))
    baris.append((nama, len(cols), np.mean(acc) * 100, np.std(acc) * 100, np.mean(f1)))

print(f"{'Subset fitur':42s} {'n':>2s} {'Akurasi (%)':>16s} {'F1-makro':>9s}")
for nama, n, m, s, f in sorted(baris, key=lambda r: -r[2]):
    print(f"{nama:42s} {n:2d} {m:9.2f} ± {s:4.2f} {f:9.3f}")