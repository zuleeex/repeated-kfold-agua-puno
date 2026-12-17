"""Paso 5: ¿un modelo es realmente mejor que otro? Diferencias emparejadas
con la corrección de Nadeau y Bengio (los pliegues comparten datos)."""
from comun import *
import numpy as np
from scipy import stats
P = pd.read_csv(RES / "auc_50_evaluaciones.csv")
n, k = len(P), 5
n_tr, n_va = 4, 1                                   # 4 partes entrenan, 1 valida
filas = []
for a, b in [("bosque", "logistica"), ("bosque", "arbol"), ("logistica", "arbol")]:
    dif = P[a] - P[b]
    media, var = dif.mean(), dif.var(ddof=1)
    t_ing = media / np.sqrt(var / n)                               # ingenuo (engañoso)
    t_cor = media / np.sqrt(var * (1/n + n_va/n_tr))               # corregido
    filas.append({"comparación": f"{NOMBRES[a]} - {NOMBRES[b]}", "diferencia AUC": media,
                  "p ingenuo": 2*stats.t.sf(abs(t_ing), n-1),
                  "p corregido": 2*stats.t.sf(abs(t_cor), n-1),
                  "gana en % de pliegues": (dif > 0).mean()*100})
T = pd.DataFrame(filas).round(4)
T.to_csv(RES / "tabla5_comparacion.csv", index=False); print(T.to_string())
fig, ax = plt.subplots(figsize=(8, 3.6))
dif = P["bosque"] - P["logistica"]
ax.hist(dif, bins=14, color=AZUL, alpha=.85); ax.axvline(0, color=NARANJA, lw=2)
ax.set_xlabel("AUC Random Forest − AUC regresión logística (por pliegue)")
ax.set_title("¿Gana el Random Forest? Diferencias en 50 pliegues")
guardar("04_diferencias.png")
