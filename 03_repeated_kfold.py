"""Paso 3: Repeated K-Fold (5 pliegues x 10 repeticiones = 50 evaluaciones)."""
from comun import *
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
d, X, y = cargar_puno()
K, R = 5, 10
cv = RepeatedStratifiedKFold(n_splits=K, n_repeats=R, random_state=42)
from sklearn.metrics import roc_auc_score
puntajes = {m: [] for m in NOMBRES}
for i, (tr, va) in enumerate(cv.split(X, y)):
    for m in NOMBRES:
        mod = crear_modelo(m).fit(X.iloc[tr], y.iloc[tr])
        puntajes[m].append(roc_auc_score(y.iloc[va], mod.predict_proba(X.iloc[va])[:, 1]))
P = pd.DataFrame(puntajes)
P["repeticion"] = np.repeat(range(1, R+1), K); P["pliegue"] = list(range(1, K+1))*R
P.to_csv(RES / "auc_50_evaluaciones.csv", index=False)
res = pd.DataFrame({m: {"AUC medio": P[m].mean(), "Desv. entre pliegues": P[m].std(),
        "Error estándar": P[m].std()/np.sqrt(len(P)),
        "Mín": P[m].min(), "Máx": P[m].max()} for m in NOMBRES}).T.round(3)
res.index = [NOMBRES[m] for m in res.index]
res.to_csv(RES / "tabla3_repeated_kfold.csv"); print(res)
fig, ax = plt.subplots(figsize=(8, 4.2))
ax.boxplot([P[m] for m in NOMBRES], tick_labels=list(NOMBRES.values()), widths=.5,
           boxprops=dict(color=AZUL), medianprops=dict(color=NARANJA, lw=2))
ax.set_ylabel("AUC en cada pliegue"); ax.set_title("Repeated K-Fold: 50 evaluaciones por modelo")
guardar("02_repeated_boxplot.png")
