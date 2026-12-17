"""Paso 2: un K-Fold de 5 pliegues repetido con 100 semillas distintas.
Cada semilla es 'un investigador' que baraja los datos distinto."""
from comun import *
import numpy as np
from sklearn.model_selection import StratifiedKFold, cross_val_score
d, X, y = cargar_puno()
filas = []
for semilla in range(100):
    cv = StratifiedKFold(5, shuffle=True, random_state=semilla)
    for m in NOMBRES:
        auc = cross_val_score(crear_modelo(m), X, y, cv=cv, scoring="roc_auc").mean()
        filas.append((semilla, m, auc))
r = pd.DataFrame(filas, columns=["semilla", "modelo", "auc"])
r.to_csv(RES / "kfold_simple_100_semillas.csv", index=False)
res = r.groupby("modelo")["auc"].agg(["mean", "std", "min", "max"]).round(3)
res.to_csv(RES / "tabla2_kfold_simple.csv"); print(res)
fig, ax = plt.subplots(figsize=(8, 4.2))
for i, m in enumerate(NOMBRES):
    v = r[r.modelo == m].auc
    ax.scatter(np.random.default_rng(1).normal(i, .05, len(v)), v, s=14, alpha=.6, color=AZUL)
    ax.hlines(v.mean(), i-.25, i+.25, color=NARANJA, lw=2)
ax.set_xticks(range(3)); ax.set_xticklabels(NOMBRES.values())
ax.set_ylabel("AUC (5 pliegues)")
ax.set_title("Un solo K-Fold: 100 semillas dan 100 respuestas distintas")
guardar("01_kfold_simple_semillas.png")
