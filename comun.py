"""Funciones que usan todos los scripts."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

RAIZ = Path(__file__).parent
DATOS, FIG, RES = RAIZ / "datos", RAIZ / "figuras", RAIZ / "resultados"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

AZUL, NARANJA, GRIS = "#2a78d6", "#eb6834", "#898781"
CATEGORICAS = ["HV201", "HV025", "HV270"]   # HV024 no se usa: en Puno es constante
NUMERICAS = ["HV040", "HV009"]
NOMBRES = {"logistica": "Regresión logística", "arbol": "Árbol de decisión",
           "bosque": "Random Forest"}

plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold",
                     "savefig.dpi": 200, "savefig.bbox": "tight"})


def cargar_puno():
    d = pd.read_csv(DATOS / "hogares_limpios.csv",
                    dtype={c: str for c in CATEGORICAS + ["HV024"]})
    d = d[d["HV024"] == "21"].reset_index(drop=True)      # 21 = Puno
    return d, d[CATEGORICAS + NUMERICAS], d["sin_agua"]


def crear_modelo(nombre, semilla=0):
    modelos = {
        "logistica": LogisticRegression(max_iter=1000),
        "arbol": DecisionTreeClassifier(max_depth=4, min_samples_leaf=10, random_state=semilla),
        "bosque": RandomForestClassifier(n_estimators=100, min_samples_leaf=5,
                                         random_state=semilla, n_jobs=-1)}
    prep = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAS),
        ("num", StandardScaler(), NUMERICAS)])
    return Pipeline([("prep", prep), ("modelo", modelos[nombre])])   # Pipeline: evita fuga


def guardar(nombre):
    plt.savefig(FIG / nombre)
    plt.close()
    print("Gráfico:", nombre)
