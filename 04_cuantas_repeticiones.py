"""Paso 4: ¿cuántas repeticiones hacen falta? 30 corridas independientes del Random Forest."""
from comun import *
import numpy as np
from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.metrics import roc_auc_score
d, X, y = cargar_puno()
RMAX, CORRIDAS = 10, 30
acum = np.zeros((CORRIDAS, RMAX))
for c in range(CORRIDAS):
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=RMAX, random_state=1000+c)
    s = []
    for tr, va in cv.split(X, y):
        mod = crear_modelo("logistica").fit(X.iloc[tr], y.iloc[tr])
        s.append(roc_auc_score(y.iloc[va], mod.predict_proba(X.iloc[va])[:, 1]))
    s = np.array(s).reshape(RMAX, 5).mean(axis=1)           # AUC medio de cada repetición
    acum[c] = np.cumsum(s) / np.arange(1, RMAX+1)           # media con 1..10 repeticiones
rep = np.arange(1, RMAX+1)
t = pd.DataFrame({"repeticiones": rep, "AUC medio": acum.mean(0).round(4),
                  "desv. entre corridas": acum.std(0).round(4)})
t.to_csv(RES / "tabla4_repeticiones.csv", index=False); print(t)
fig, ax = plt.subplots(figsize=(8, 4.2))
for fila in acum: ax.plot(rep, fila, color=GRIS, alpha=.35, lw=1)
ax.plot(rep, acum.mean(0), color=NARANJA, lw=2.5, label="Promedio de las 30 corridas")
ax.set_xlabel("Número de repeticiones"); ax.set_ylabel("AUC medio acumulado")
ax.set_title("Más repeticiones: las estimaciones se juntan"); ax.legend(frameon=False)
guardar("03_cuantas_repeticiones.png")
