"""Paso 1: datos de Puno (ENDES 2025) y variable objetivo."""
from comun import *
d, X, y = cargar_puno()
print("Hogares de Puno:", len(d), "| conglomerados:", d["HV001"].nunique())
print("Sin agua todo el día:", y.sum(), f"({y.mean():.1%})")
tab = pd.DataFrame({"hogares": [len(d), d.HV025.eq("1").sum(), d.HV025.eq("2").sum()],
                    "sin_agua_%": [100*y.mean(),
                                   100*y[d.HV025 == "1"].mean(), 100*y[d.HV025 == "2"].mean()]},
                   index=["Puno", "Urbano", "Rural"]).round(1)
tab.to_csv(RES / "tabla1_puno.csv"); print(tab)
