# Repeated K-Fold con datos de agua en Puno (ENDES 2025)

Trabajo del curso Ciencia de Datos 2026-II (UNA Puno, docente Fred Torres Cruz).
Subtema: **Repeated K-Fold**. Autora: Zulema Yasmile Luque Cornejo (código 227665).

## Pregunta
Puno tiene solo 746 hogares en la muestra. Con tan pocos datos, ¿qué tan confiable es
la evaluación de un modelo con un solo K-Fold, y qué aporta repetirlo?

## Datos
ENDES 2025 (INEI), módulos RECH0 y RECH23, ya limpios en `datos/hogares_limpios.csv`
(Puno: 746 hogares, 357 sin agua para beber todo el día). Objetivo: `sin_agua`.
Predictoras: fuente de agua (HV201), área (HV025), riqueza (HV270), altitud (HV040), personas (HV009).

## Qué se hace
| Script | Contenido |
|---|---|
| `01_datos_puno.py` | Datos de Puno y variable objetivo |
| `02_un_kfold_es_suerte.py` | K-Fold simple con 100 semillas distintas |
| `03_repeated_kfold.py` | Repeated K-Fold (5 pliegues x 10 repeticiones = 50 evaluaciones) |
| `04_cuantas_repeticiones.py` | Cuántas repeticiones hacen falta (30 corridas) |
| `05_comparar_modelos.py` | Comparación de modelos con corrección de Nadeau y Bengio |

Modelos: regresión logística, árbol de decisión, Random Forest (dentro de un `Pipeline`, sin fuga de información).

## Resultados principales (AUC)
- Regresión logística 0,812; árbol 0,884; Random Forest 0,889 (Repeated K-Fold, 50 evaluaciones).
- Un pliegue suelto varía entre 0,75 y 0,95: confiar en uno solo es riesgoso.
- Con 10 repeticiones, la dispersión entre corridas baja de 0,0033 a 0,0011.
- Random Forest vs árbol: la prueba ingenua da p = 0,038 ("significativo"), la corregida p = 0,565: no se puede afirmar que uno sea mejor.

## Limitaciones
Validación estratificada que mezcla hogares vecinos (conglomerados): las cifras son más optimistas que con validación agrupada. Un solo año. Sin ponderación muestral.

## Reproducir
```
git clone https://github.com/zuleeex/repeated-kfold-agua-puno.git
cd repeated-kfold-agua-puno
py -m pip install -r requirements.txt
py 01_datos_puno.py
py 02_un_kfold_es_suerte.py
py 03_repeated_kfold.py
py 04_cuantas_repeticiones.py
py 05_comparar_modelos.py
```
Los gráficos quedan en `figuras/` y las tablas en `resultados/`.
