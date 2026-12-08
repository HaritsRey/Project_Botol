import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

FITUR = ['Mean_S', 'Mean_V', 'Contrast', 'Homogeneity', 'Highlight', 'Edge_Dens']
df = pd.read_csv('dataset_botol.csv'); y = df.Label
g = df.Sumber.astype('category').cat.codes.values
pipe = Pipeline([('s', StandardScaler()), ('m', SVC(kernel='rbf', class_weight='balanced'))])
grid = {'m__C': [0.1, 1, 10, 100], 'm__gamma': ['scale', 0.01, 0.1, 1]}
a = []
for seed in range(100, 120):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
    gs = GridSearchCV(pipe, grid, cv=StratifiedGroupKFold(4, shuffle=True, random_state=seed),
                      scoring='f1_macro', n_jobs=-1)
    yp = np.empty(len(y))
    for tr, te in cv.split(df[FITUR], y, g):
        gs.fit(df.iloc[tr][FITUR], y.iloc[tr], groups=g[tr]); yp[te] = gs.predict(df.iloc[te][FITUR])
    a.append(accuracy_score(y, yp))
print(f"Nested CV 20 seed: {np.mean(a)*100:.2f}% ± {np.std(a)*100:.2f} (min {min(a)*100:.1f}, max {max(a)*100:.1f})")