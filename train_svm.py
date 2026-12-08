import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.metrics import (classification_report, confusion_matrix, accuracy_score,
                             precision_recall_fscore_support, ConfusionMatrixDisplay)

FITUR = ['Mean_S', 'Mean_V', 'Contrast', 'Homogeneity', 'Highlight', 'Edge_Dens']
NAMA = ['Plastik', 'Kaca']

# 1. Baca dataset (kolom Nama_Kelas / Sumber hanya keterangan, BUKAN fitur)
df = pd.read_csv('dataset_botol.csv')
X = df[FITUR]
y = df['Label']

# 2. Grup = foto asli. Semua varian augmentasi satu foto harus berada di sisi yang sama
#    (train ATAU test) supaya tidak terjadi kebocoran data.
if 'Sumber' in df.columns:
    groups = df['Sumber'].astype('category').cat.codes.values
else:
    groups = np.arange(len(df)) // 6  # 6 varian per foto (urutan dari ekstraksi.py)

print("Distribusi kelas:\n", y.map(dict(enumerate(NAMA))).value_counts(), "\n")

# 3. Split 80:20 per foto DAN stratified (proporsi kelas tetap seimbang di train & test)
sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
tr, te = next(sgkf.split(X, y, groups))
X_train, X_test, y_train, y_test = X.iloc[tr], X.iloc[te], y.iloc[tr], y.iloc[te]
g_train = groups[tr]
print(f"Train: {len(X_train)} baris ({len(set(g_train))} foto) | Test: {len(X_test)} baris ({len(set(groups[te]))} foto)")
print("Train per kelas:", y_train.value_counts().sort_index().tolist(), "| Test per kelas:", y_test.value_counts().sort_index().tolist(), "\n")

# 4. Pipeline (scaler di dalam pipeline -> tidak bocor saat CV) + SVM RBF
pipe = Pipeline([('scaler', StandardScaler()),
                 ('svm', SVC(kernel='rbf', class_weight='balanced', random_state=42))])

# Baseline (hyperparameter awal)
baseline = pipe.fit(X_train, y_train)
acc_base = accuracy_score(y_test, baseline.predict(X_test))

# 5. Tuning hyperparameter dengan GroupKFold pada data train
grid = {'svm__C': [0.1, 1, 10, 100], 'svm__gamma': ['scale', 0.01, 0.1, 1],
        'svm__kernel': ['rbf', 'linear']}
gs = GridSearchCV(pipe, grid, cv=StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42), scoring='f1_macro', n_jobs=-1)
gs.fit(X_train, y_train, groups=g_train)
model = gs.best_estimator_
print("Parameter terbaik:", gs.best_params_, "| F1-macro CV:", round(gs.best_score_, 4), "\n")

# 6. Evaluasi pada test set
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)
p, r, f, s = precision_recall_fscore_support(y_test, y_pred, labels=[0, 1])
print("=" * 50)
print(f"AKURASI TEST (tuned): {acc*100:.2f}%  | baseline: {acc_base*100:.2f}%")
print("=" * 50)
print("\n--- CONFUSION MATRIX ---\n", cm)
print("\n--- CLASSIFICATION REPORT ---")
print(classification_report(y_test, y_pred, target_names=NAMA, zero_division=0))

# 7. Validasi silang seluruh data (StratifiedGroupKFold 5-fold) sebagai pembanding yang lebih stabil
cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
y_cv = cross_val_predict(model, X, y, cv=cv, groups=groups)
acc_cv = accuracy_score(y, y_cv)
cm_cv = confusion_matrix(y, y_cv)
print(f"Akurasi StratifiedGroupKFold 5-fold (seluruh data): {acc_cv*100:.2f}%")

# 8. Grafik
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
ConfusionMatrixDisplay(cm, display_labels=NAMA).plot(ax=ax[0], colorbar=False, cmap='Blues')
ax[0].set_title('Confusion Matrix (Test Set)')
ConfusionMatrixDisplay(cm_cv, display_labels=NAMA).plot(ax=ax[1], colorbar=False, cmap='Blues')
ax[1].set_title('Confusion Matrix (StratifiedGroupKFold 5-fold)')
plt.tight_layout(); plt.savefig('confusion_matrix.png', dpi=150); plt.close()

idx = np.arange(2); w = 0.25
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(idx - w, p, w, label='Precision'); ax.bar(idx, r, w, label='Recall'); ax.bar(idx + w, f, w, label='F1-Score')
ax.set_xticks(idx); ax.set_xticklabels(NAMA); ax.set_ylim(0, 1.05); ax.set_title('Performa per Kelas (Test Set)')
ax.legend(); plt.tight_layout(); plt.savefig('metrik_per_kelas.png', dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(6, 4))
for k, nm in enumerate(NAMA):
    ax.hist(df.loc[df.Label == k, 'Mean_S'], bins=20, alpha=.6, label=nm)
ax.set_xlabel('Mean_S (saturasi)'); ax.set_ylabel('Frekuensi'); ax.set_title('Distribusi Mean_S per Kelas'); ax.legend()
plt.tight_layout(); plt.savefig('distribusi_fitur.png', dpi=150); plt.close()

# 9. Simpan model, scaler (sudah di dalam pipeline) dan ringkasan hasil
joblib.dump(model, 'model_svm_botol.pkl')
joblib.dump(model.named_steps['scaler'], 'scaler_botol.pkl')
json.dump({'best_params': gs.best_params_, 'cv_f1_macro': gs.best_score_, 'acc_baseline': acc_base,
           'acc_test': acc, 'acc_groupkfold': acc_cv,
           'precision': p.tolist(), 'recall': r.tolist(), 'f1': f.tolist(), 'support': s.tolist(),
           'cm_test': cm.tolist(), 'cm_cv': cm_cv.tolist()},
          open('hasil.json', 'w'), indent=2, default=float)
print("\nModel, scaler, grafik, dan hasil.json berhasil disimpan.")
