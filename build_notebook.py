"""Genera main.ipynb con el pipeline completo de minería de datos."""
import json
from pathlib import Path


def md(source: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": source.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


cells = []

# --- Bloque 0 ---
cells.append(md("""# Proyecto Final — Minería de Datos
## Pipeline Integral: Preprocesamiento → Clustering → Reglas de Asociación → Series de Tiempo

**Dataset:** información sociodemográfica, académica y de seguimiento de estudiantes (`dataset.xlsx`).

**Objetivo:** análisis unificado donde cada fase alimenta a la siguiente sobre un mismo `df_limpio`.

---

### Bitácora de autocontextualización

| Fase | Estado | Criterio de salida |
|------|--------|-------------------|
| Fase 0: Diagnóstico de granularidad | EN PROGRESO | Rama A o B definida |
| Fase 1: Preprocesamiento avanzado | PENDIENTE | `df_limpio` sin nulos críticos, `target_alto_puntaje` |
| Fase 2: Clustering DBSCAN | PENDIENTE | `cluster_dbscan` + métricas |
| Fase 3: Reglas ECLAT | PENDIENTE | `rules_df` + visualizaciones |
| Fase 4: Series de tiempo | PENDIENTE | SAX + Lossy Counting |
"""))

cells.append(code("""# Propósito: configuración global, imports y estilo visual.
import warnings
warnings.filterwarnings('ignore')

import re
import unicodedata
from itertools import combinations
from math import ceil

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import euclidean
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    pairwise_distances,
    silhouette_score,
)
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import MinMaxScaler, StandardScaler

pd.set_option('display.max_columns', None)
sns.set_theme(style='whitegrid', palette='muted')
plt.rcParams['figure.figsize'] = (10, 6)
plt.rcParams['axes.titlesize'] = 15
plt.rcParams['axes.titleweight'] = 'bold'
plt.rcParams['axes.labelsize'] = 12

print('Librerías cargadas correctamente.')
"""))

cells.append(code("""# Propósito: cargar el dataset crudo.
df_raw = pd.read_excel('dataset.xlsx')
print('Dimensiones:', df_raw.shape)
display(df_raw.head())
"""))

# --- Utilidades ---
cells.append(md("## Utilidades reutilizables\nFunciones adaptadas de los talleres de preprocesamiento, clasificación y reglas de asociación."))

UTILS_CODE = Path(__file__).parent.joinpath("notebook_utils.py").read_text(encoding="utf-8")


cells.append(code(UTILS_CODE + "\nprint('Utilidades definidas.')\n"))

# --- Fase 0 ---
cells.append(md("""---
## Fase 0 — Diagnóstico de granularidad temporal

**Objetivo:** determinar si el dataset es longitudinal (múltiples registros por estudiante) o predominantemente estático, antes de cualquier deduplicación.
"""))

cells.append(code("""# Propósito: diagnóstico de granularidad y decisión de rama temporal.
df_diag = normalizar_nombres_columnas(df_raw)

registros_por_id = df_diag['id'].value_counts()
tiene_multiples = (registros_por_id > 1).sum()
total_ids = registros_por_id.shape[0]
pct_multiples = tiene_multiples / total_ids * 100 if total_ids else 0

print(f'Total de IDs únicos: {total_ids}')
print(f'IDs con más de un registro: {tiene_multiples} ({pct_multiples:.1f}%)')
print(f'Máx. registros por ID: {registros_por_id.max()}')
print(f'Promedio de registros por ID: {registros_por_id.mean():.2f}')

if pct_multiples > 10:
    RAMA_TEMPORAL = 'A'
    print('\\n>>> Rama A activada: dataset LONGITUDINAL')
    print('    Deduplicación por (id, fecha_realizacion). Fase 4: series por estudiante.')
else:
    RAMA_TEMPORAL = 'B'
    print('\\n>>> Rama B activada: dataset ESTÁTICO')
    print('    Deduplicación por id. Fase 4: series agregadas por cohorte.')

display(registros_por_id.head(10).to_frame('registros'))
"""))

cells.append(md("""### Interpretación Fase 0
Si más del 10% de los IDs tienen múltiples filas, conservamos la estructura longitudinal para minería de secuencias. En caso contrario, agregamos series por grupos temporales.
"""))

# --- Fase 1 ---
cells.append(md("""---
## Fase 1 — Preprocesamiento avanzado
"""))

cells.append(md("### 1.1 Normalización de nombres de columnas"))
cells.append(code("""# Propósito: normalizar nombres de columnas.
df = normalizar_nombres_columnas(df_raw)
print('Columnas normalizadas:', len(df.columns))
df.columns.tolist()[:10]
"""))

cells.append(md("### 1.2 Inspección estructural inicial"))
cells.append(code("""# Propósito: exploración inicial del dataset.
print('=== info() ===')
df.info()
print('\\n=== dtypes ===')
display(df.dtypes.to_frame('tipo'))
print('\\n=== describe ===')
display(df.describe(include='all').T.head(20))
"""))

cells.append(md("### 1.3 Eliminación de duplicados (3 capas)"))
cells.append(code("""# Propósito: eliminar duplicados en tres capas secuenciales.
df_work = df.copy()

# Capa 1 — Por ID (o clave compuesta si longitudinal)
if RAMA_TEMPORAL == 'A' and 'fecha_realizacion' in df_work.columns:
    subset_id = ['id', 'fecha_realizacion']
    capa = 'id + fecha_realizacion'
else:
    subset_id = ['id']
    capa = 'id'

dup1 = df_work.duplicated(subset=subset_id).sum()
print(f'Capa 1 ({capa}): duplicados encontrados = {dup1}')
df_cleaned = df_work.drop_duplicates(subset=subset_id, keep='first')
print(f'Filas tras capa 1: {len(df_cleaned)}')

# Capa 2 — Por estructura (todas las columnas excepto id)
index_estructura = [c for c in df_cleaned.columns if c != 'id']
dup2 = df_cleaned.duplicated(subset=index_estructura).sum()
print(f'Capa 2 (estructura): duplicados = {dup2}')
df_cleaned = df_cleaned.drop_duplicates(subset=index_estructura, keep='first')

# Capa 3 — Variables sociodemográficas significativas
index_socio = [
    'genero', 'fecha_de_nacimiento', 'municipio', 'departamento',
    'estrato', 'nivel_academico', 'programa',
]
index_socio = [c for c in index_socio if c in df_cleaned.columns]
dup3 = df_cleaned.duplicated(subset=index_socio).sum()
print(f'Capa 3 (sociodemográfico): duplicados = {dup3}')
df_cleaned = df_cleaned.drop_duplicates(subset=index_socio, keep='first')
print(f'Filas finales tras 3 capas: {len(df_cleaned)}')
"""))

cells.append(md("### 1.4 Detección de valores faltantes"))
cells.append(code("""# Propósito: reportar y visualizar valores faltantes.
tabla_nulos = pd.DataFrame({
    'cantidad_nulos': df_cleaned.isnull().sum(),
    'porcentaje_%': (df_cleaned.isnull().sum() / len(df_cleaned)) * 100,
}).sort_values('cantidad_nulos', ascending=False)
tabla_nulos = tabla_nulos[tabla_nulos['cantidad_nulos'] > 0]
display(tabla_nulos.head(20))

if not tabla_nulos.empty:
    plt.figure(figsize=(10, max(4, len(tabla_nulos.head(15)) * 0.35)))
    tn = tabla_nulos.head(15).reset_index(names='columna')
    sns.barplot(data=tn, y='columna', x='porcentaje_%', palette='viridis')
    plt.title('Porcentaje de valores faltantes por columna')
    plt.xlabel('Porcentaje (%)')
    plt.ylabel('Columna')
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(12, 6))
    sns.heatmap(df_cleaned.isnull(), cbar=True, yticklabels=False, cmap='YlOrRd')
    plt.title('Mapa de calor de valores faltantes')
    plt.tight_layout()
    plt.show()
else:
    print('No hay valores faltantes tras la limpieza inicial.')
"""))

cells.append(md("### 1.5 Imputación de valores faltantes (media, mediana, moda, regresión)"))
cells.append(code("""# Propósito: aplicar cuatro estrategias de imputación y compararlas.
columnas_numericas = [c for c in ['puntaje', 'nivel', 'estrato'] if c in df_cleaned.columns]
df_cleaned = asegurar_numericos(df_cleaned, columnas_numericas)

df_media = df_cleaned.copy()
for col in columnas_numericas:
    df_media[col] = df_media[col].fillna(df_media[col].mean())

df_mediana = df_cleaned.copy()
for col in columnas_numericas:
    df_mediana[col] = df_mediana[col].fillna(df_mediana[col].median())

df_moda = df_cleaned.copy()
for col in df_moda.columns:
    moda = df_moda[col].mode()
    if moda.size > 0:
        df_moda[col] = df_moda[col].fillna(moda.iloc[0])

columnas_binarias_objetivo = [
    c for c in [
        'tiene_internet', 'tiene_computadora', 'trabaja_actualmente',
        'tiene_14_horas_a_la_semana', 'cabeza_de_familia', 'es_campesino',
        'victima_del_conflicto_armado',
    ]
    if c in df_cleaned.columns and df_cleaned[c].isnull().any()
]

columnas_predictoras = [
    c for c in ['estrato', 'departamento', 'nivel_academico', 'programa', 'modalidad', 'genero']
    if c in df_cleaned.columns
]

# Pre-imputar predictores con moda para regresión
df_para_reg = df_cleaned.copy()
for col in df_para_reg.columns:
    moda = df_para_reg[col].mode()
    if moda.size > 0:
        df_para_reg[col] = df_para_reg[col].fillna(moda.iloc[0])
for col in columnas_numericas:
    df_para_reg[col] = df_para_reg[col].fillna(df_para_reg[col].median())

objetivos_reg = columnas_binarias_objetivo + [c for c in columnas_numericas if df_para_reg[c].isnull().any()]
df_regresion = imputacion_por_regresion(df_para_reg, objetivos_reg, columnas_predictoras)

# Rellenar residuales con moda
for col in df_regresion.columns:
    if df_regresion[col].isnull().any():
        moda = df_regresion[col].mode()
        if moda.size > 0:
            df_regresion[col] = df_regresion[col].fillna(moda.iloc[0])

print('Nulos restantes en df_regresion:', df_regresion.isnull().sum().sum())
"""))

cells.append(code("""# Propósito: comparativa estadística entre estrategias de imputación.
tabla_comparativa = comparar_estadisticas(df_cleaned, df_media, df_mediana, df_moda, df_regresion)
display(tabla_comparativa)

if not tabla_comparativa.empty:
    g = sns.catplot(
        data=tabla_comparativa, x='Nombre del Dataset', y='Media',
        hue='Variable', kind='bar', height=5, aspect=1.8,
    )
    g.fig.suptitle('Comparativa de medias por estrategia de imputación', y=1.02)
    plt.show()
"""))

cells.append(md("### 1.6 Validación de formatos y consistencia"))
cells.append(code("""# Propósito: validar y normalizar formatos; df_regresion es la base maestra.
df_validado, reporte_validacion = validar_y_normalizar(df_regresion)
display(reporte_validacion)
"""))

cells.append(md("### 1.7 Escalamiento uniforme de variables"))
cells.append(code("""# Propósito: crear columnas escaladas para clustering.
df_limpio = df_validado.copy()

# Ingeniería de características previa al escalamiento (fechas necesarias)
if 'fecha_de_nacimiento' in df_limpio.columns and 'fecha_de_registro' in df_limpio.columns:
    df_limpio['edad'] = (
        (df_limpio['fecha_de_registro'] - df_limpio['fecha_de_nacimiento']).dt.days / 365.25
    )
    df_limpio['edad'] = df_limpio['edad'].clip(lower=0, upper=120)

if 'fecha_realizacion' in df_limpio.columns and 'fecha_de_registro' in df_limpio.columns:
    df_limpio['brecha_registro_realizacion'] = (
        df_limpio['fecha_realizacion'] - df_limpio['fecha_de_registro']
    ).dt.days

cols_escalar = [c for c in ['puntaje', 'nivel', 'estrato', 'edad', 'brecha_registro_realizacion'] if c in df_limpio.columns]
cols_escalar = [c for c in cols_escalar if df_limpio[c].notna().sum() > 0]

for col in cols_escalar:
    vals = df_limpio[[col]].astype(float)
    vals = vals.fillna(vals.median().iloc[0] if vals.notna().any().any() else 0)
    mm = MinMaxScaler()
    ss = StandardScaler()
    df_limpio[f'{col}_norm'] = mm.fit_transform(vals)
    df_limpio[f'{col}_scaled'] = ss.fit_transform(vals)

print('Columnas escaladas:', [c for c in df_limpio.columns if c.endswith('_scaled')])
"""))

cells.append(md("### 1.8 Ingeniería de características"))
cells.append(code("""# Propósito: variables derivadas para ECLAT y análisis.
if 'edad' in df_limpio.columns:
    df_limpio['grupo_edad'] = pd.cut(
        df_limpio['edad'],
        bins=[0, 18, 25, 30, 45, 100],
        labels=['menor_18', '18_25', '25_30', '30_45', '45_mas'],
        include_lowest=True,
    )

if 'fecha_realizacion' in df_limpio.columns:
    df_limpio['mes_realizacion'] = df_limpio['fecha_realizacion'].dt.month
    df_limpio['anio_realizacion'] = df_limpio['fecha_realizacion'].dt.year
    df_limpio['trimestre_realizacion'] = df_limpio['fecha_realizacion'].dt.quarter

# Target alto puntaje (percentil 75)
q3 = df_limpio['puntaje'].quantile(0.75) if 'puntaje' in df_limpio.columns else np.nan
puntajes_positivos = df_limpio.loc[df_limpio['puntaje'] > 0, 'puntaje'] if 'puntaje' in df_limpio.columns else pd.Series(dtype=float)

if pd.notna(q3) and q3 > 0:
    umbral = q3
    criterio_target = 'percentil 75 del puntaje'
elif not puntajes_positivos.empty:
    umbral = puntajes_positivos.min()
    criterio_target = 'mínimo puntaje positivo'
else:
    raise ValueError('No hay valores de puntaje suficientes para construir el target.')

df_limpio['target_alto_puntaje'] = (df_limpio['puntaje'] >= umbral).astype(int)
print(f'Criterio del target: {criterio_target} (umbral={umbral:.2f})')
print(df_limpio['target_alto_puntaje'].value_counts())

# Agrupar programas de alta cardinalidad para fases posteriores
if 'programa' in df_limpio.columns and df_limpio['programa'].nunique() > 15:
    df_limpio['programa_agrupado'] = agrupar_categorias_raras(df_limpio['programa'], top_n=10)
else:
    df_limpio['programa_agrupado'] = df_limpio.get('programa', 'sin_programa')

if 'municipio' in df_limpio.columns and df_limpio['municipio'].nunique() > 20:
    df_limpio['municipio_agrupado'] = agrupar_categorias_raras(df_limpio['municipio'], top_n=10)
"""))

cells.append(md("### 1.9 Criterio de salida — Fase 1"))
cells.append(code("""# Propósito: verificar criterios de salida de preprocesamiento.
nulos = df_limpio.isnull().sum()
nulos_relevantes = nulos[nulos > 0]
print('Shape final:', df_limpio.shape)
print('\\nColumnas nuevas:', [c for c in df_limpio.columns if c not in df_raw.columns])
display(nulos_relevantes.head(15) if len(nulos_relevantes) else pd.Series({'estado': 'sin nulos'}))

if 'puntaje' in df_limpio.columns:
    df_limpio['puntaje'].hist(bins=30, color='steelblue', edgecolor='white')
    plt.title('Distribución de puntaje (df_limpio)')
    plt.xlabel('Puntaje')
    plt.ylabel('Frecuencia')
    plt.tight_layout()
    plt.show()
"""))

cells.append(md("""### Resumen ejecutivo — Fase 1

- Se normalizaron columnas y se eliminaron duplicados en tres capas según la rama temporal.
- Se compararon imputación por media, mediana, moda y regresión logística; **`df_limpio`** usa la estrategia por regresión + validación.
- Se crearon `edad`, `grupo_edad`, componentes temporales, `target_alto_puntaje` y columnas `*_scaled` para clustering.
"""))

# --- Fase 2 ---
cells.append(md("""---
## Fase 2 — Segmentación DBSCAN
"""))

cells.append(code("""# Propósito: preparar matriz de características escaladas para DBSCAN.
cols_cluster = [c for c in df_limpio.columns if c.endswith('_scaled')]
cols_cluster = [c for c in cols_cluster if df_limpio[c].notna().all()]

if not cols_cluster:
    raise ValueError('No hay columnas _scaled disponibles para clustering.')

X_scaled = df_limpio[cols_cluster].astype(float).values
print('Variables para clustering:', cols_cluster)
print('Shape X_scaled:', X_scaled.shape)
"""))

cells.append(code("""# Propósito: gráfico K-distancia para estimar eps.
k = 5
min_samples_candidato = 5

neighbors = NearestNeighbors(n_neighbors=k)
neighbors.fit(X_scaled)
distances, _ = neighbors.kneighbors(X_scaled)
distancias_k = np.sort(distances[:, k - 1])[::-1]

# Estimar eps en el percentil 90 del codo (heurística)
eps_elegido = float(np.percentile(distancias_k, 90))
min_samples_elegido = min_samples_candidato

plt.figure(figsize=(10, 5))
plt.plot(distancias_k, color='steelblue')
plt.title('Gráfico de K-Distancia para estimación de eps (DBSCAN)')
plt.xlabel('Puntos ordenados')
plt.ylabel(f'Distancia al {k}° vecino más cercano')
plt.axhline(y=eps_elegido, color='red', linestyle='--', label=f'eps = {eps_elegido:.4f}')
plt.legend()
plt.tight_layout()
plt.show()

print(f'eps elegido: {eps_elegido:.4f}')
print(f'min_samples elegido: {min_samples_elegido}')
"""))

cells.append(code("""# Propósito: entrenar DBSCAN e inyectar etiquetas en df_limpio.
dbscan = DBSCAN(eps=eps_elegido, min_samples=min_samples_elegido)
labels = dbscan.fit_predict(X_scaled)

df_limpio['cluster_dbscan'] = labels.astype(str)
df_limpio['cluster_dbscan'] = df_limpio['cluster_dbscan'].replace({'-1': 'ruido'})
df_limpio['cluster_dbscan'] = df_limpio['cluster_dbscan'].apply(
    lambda x: 'ruido' if x == 'ruido' else f'cluster_{x}'
)

mask_no_ruido = labels != -1
n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
n_ruido = (labels == -1).sum()
n_core = len(dbscan.core_sample_indices_)
n_border = mask_no_ruido.sum() - n_core
pct_ruido = n_ruido / len(labels) * 100

print('=' * 50)
print('REPORTE DBSCAN')
print('=' * 50)
print(f'Clusters encontrados: {n_clusters}')
print(f'Puntos de ruido (-1): {n_ruido} ({pct_ruido:.1f}%)')
print(f'Puntos núcleo (core): {n_core}')
print(f'Puntos frontera (border): {n_border}')

if mask_no_ruido.sum() > 1 and n_clusters > 1:
    silhouette = silhouette_score(X_scaled[mask_no_ruido], labels[mask_no_ruido])
    davies = davies_bouldin_score(X_scaled[mask_no_ruido], labels[mask_no_ruido])
    calinski = calinski_harabasz_score(X_scaled[mask_no_ruido], labels[mask_no_ruido])
    print(f'\\nSilueta: {silhouette:.4f}')
    print(f'Davies-Bouldin: {davies:.4f}')
    print(f'Calinski-Harabasz: {calinski:.4f}')
else:
    print('\\nMétricas internas no calculables (pocos clusters o mucho ruido).')

if pct_ruido > 80:
    print('\\n⚠️ ADVERTENCIA: más del 80% de puntos clasificados como ruido. Considerar reajustar eps.')

display(df_limpio['cluster_dbscan'].value_counts())
"""))

cells.append(code("""# Propósito: visualizaciones de clustering DBSCAN.
# PCA 2D
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

plt.figure(figsize=(10, 6))
for cl in sorted(df_limpio['cluster_dbscan'].unique()):
    mask = df_limpio['cluster_dbscan'] == cl
    color = 'gray' if cl == 'ruido' else None
    alpha = 0.35 if cl == 'ruido' else 0.7
    plt.scatter(X_pca[mask, 0], X_pca[mask, 1], label=cl, alpha=alpha, s=25, c=color)
plt.title('DBSCAN — Proyección PCA (2 componentes)')
plt.xlabel('PC1')
plt.ylabel('PC2')
plt.legend(bbox_to_anchor=(1.02, 1), loc='upper left', fontsize=8)
plt.tight_layout()
plt.show()

# Barras por cluster
plt.figure(figsize=(8, 4))
df_limpio['cluster_dbscan'].value_counts().plot(kind='bar', color='steelblue', edgecolor='white')
plt.title('Conteo de registros por cluster DBSCAN')
plt.xlabel('Cluster')
plt.ylabel('Cantidad')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# Boxplot puntaje por cluster
if 'puntaje' in df_limpio.columns:
    plt.figure(figsize=(10, 5))
    orden = df_limpio.groupby('cluster_dbscan')['puntaje'].median().sort_values().index
    sns.boxplot(data=df_limpio, x='cluster_dbscan', y='puntaje', order=orden, palette='Set2')
    plt.title('Distribución de puntaje por cluster')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
"""))

cells.append(md("""### Resumen ejecutivo — Fase 2

DBSCAN identificó perfiles latentes y puntos atípicos (`ruido`) sobre variables escaladas. Los boxplots de `puntaje` por cluster permiten interpretar el rendimiento académico de cada segmento. La columna `cluster_dbscan` queda disponible para reglas de asociación.
"""))

# --- Fase 3 ---
cells.append(md("""---
## Fase 3 — Reglas de asociación (ECLAT)
"""))

cells.append(code("""# Propósito: codificación One-Hot y parámetros ECLAT.
MIN_SUPPORT = 0.15
MAX_ITEMSET = 3
MIN_CONFIDENCE = 0.4
MIN_LIFT = 1.2

col_programa = 'programa_agrupado' if 'programa_agrupado' in df_limpio.columns else 'programa'

columnas_ohe = [
    c for c in [
        'genero', 'grupo_edad', 'estrato', 'modalidad', col_programa, 'region',
        'tiene_internet', 'tiene_computadora', 'trabaja_actualmente',
        'cluster_dbscan', 'target_alto_puntaje',
    ]
    if c in df_limpio.columns
]

df_ohe_input = df_limpio[columnas_ohe].copy()
for c in df_ohe_input.columns:
    df_ohe_input[c] = df_ohe_input[c].astype(str)

df_ohe = pd.get_dummies(df_ohe_input, prefix_sep='=').astype(int)
PRODUCT_COLUMNS = list(df_ohe.columns)

print(f'Matriz OHE: {df_ohe.shape[0]} transacciones x {df_ohe.shape[1]} items')
if df_ohe.shape[1] > 500:
    print('⚠️ Más de 500 columnas OHE — revisar cardinalidad.')
"""))

cells.append(code("""# Propósito: frecuencias pre-ECLAT (top 20 items).
freq_items = df_ohe.sum().sort_values(ascending=False).head(20)

plt.figure(figsize=(10, 6))
freq_items.plot(kind='barh', color='teal', edgecolor='white')
plt.title('Top 20 items más frecuentes (matriz binaria)')
plt.xlabel('Frecuencia (conteo)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
"""))

cells.append(code("""# Propósito: ejecutar ECLAT y generar reglas.
freq_df, support_cache, productos_df = run_eclat(
    df_ohe, MIN_SUPPORT, MAX_ITEMSET, product_cols=PRODUCT_COLUMNS,
)

print(f'Itemsets frecuentes: {len(freq_df)}')
display(freq_df.head(15))

rules_df = generate_rules(freq_df, support_cache, MIN_CONFIDENCE, MIN_LIFT)
rules_df = rules_df.sort_values('lift', ascending=False)
print(f'\\nReglas generadas: {len(rules_df)}')
display(rules_df.head(15))
"""))

cells.append(code("""# Propósito: reglas focalizadas (alto puntaje y ruido DBSCAN).
if not rules_df.empty:
    reglas_alto = rules_df[rules_df['consequent'].str.contains('target_alto_puntaje=1', na=False)]
    reglas_ruido = rules_df[rules_df['consequent'].str.contains('cluster_dbscan=ruido', na=False)]
    print('=== Reglas con consecuente: alto puntaje ===')
    display(reglas_alto.head(10))
    print('=== Reglas con consecuente: ruido DBSCAN ===')
    display(reglas_ruido.head(10))
"""))

cells.append(code("""# Propósito: visualizaciones de reglas de asociación.
if not rules_df.empty:
    # 1. Scatter soporte vs confianza
    plt.figure(figsize=(10, 6))
    scatter = plt.scatter(
        rules_df['support'], rules_df['confidence'],
        s=rules_df['lift'] * 80, c=rules_df['lift'],
        cmap='RdYlGn', alpha=0.6, edgecolors='gray', linewidths=0.3,
    )
    plt.colorbar(scatter, label='Lift')
    plt.xlabel('Soporte')
    plt.ylabel('Confianza')
    plt.title('ECLAT — Reglas de asociación (tamaño = Lift)')
    plt.tight_layout()
    plt.show()

    # 2. Heatmap lift (top reglas)
    top_rules = rules_df.head(min(20, len(rules_df)))
    if len(top_rules) >= 2:
        labels_h = [f"{r['antecedent'][:20]}→{r['consequent'][:15]}" for _, r in top_rules.iterrows()]
        heat = top_rules[['support', 'confidence', 'lift']].values
        plt.figure(figsize=(8, max(4, len(top_rules) * 0.35)))
        sns.heatmap(heat, annot=True, fmt='.2f', cmap='YlOrRd',
                    yticklabels=labels_h, xticklabels=['Soporte', 'Confianza', 'Lift'])
        plt.title('Heatmap de métricas — Top reglas')
        plt.tight_layout()
        plt.show()

    # 3. Red de afinidad (top 25)
    top_net = rules_df.head(min(25, len(rules_df)))
    graph = nx.DiGraph()
    for _, r in top_net.iterrows():
        graph.add_edge(r['antecedent'][:30], r['consequent'][:30], weight=r['lift'])
    if graph.number_of_edges() > 0:
        plt.figure(figsize=(12, 8))
        pos = nx.spring_layout(graph, seed=42, k=1.5)
        nx.draw_networkx_nodes(graph, pos, node_size=400, node_color='lightblue')
        nx.draw_networkx_labels(graph, pos, font_size=7)
        nx.draw_networkx_edges(graph, pos, edge_color='gray', arrows=True, alpha=0.6)
        plt.title('Red de afinidad — Top reglas (peso = lift)')
        plt.axis('off')
        plt.tight_layout()
        plt.show()

    # 4. Histogramas de métricas
    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax, col in zip(axes, ['support', 'confidence', 'lift']):
        rules_df[col].hist(ax=ax, bins=20, color='coral', edgecolor='white')
        ax.set_title(col.capitalize())
    plt.suptitle('Distribución de métricas de reglas')
    plt.tight_layout()
    plt.show()
"""))

cells.append(code("""# Propósito: ECLAT segmentado por estrato y cluster.
def eclat_segmentado(df_base, col_segmento, min_sup=None):
    min_sup = min_sup or MIN_SUPPORT
    resultados = {}
    for val in df_base[col_segmento].dropna().unique()[:8]:
        sub = df_base[df_base[col_segmento] == val]
        if len(sub) < 30:
            continue
        sub_ohe = pd.get_dummies(sub[columnas_ohe].astype(str), prefix_sep='=').astype(int)
        if sub_ohe.shape[1] == 0:
            continue
        fdf, scache, _ = run_eclat(sub_ohe, min_sup, MAX_ITEMSET, product_cols=list(sub_ohe.columns))
        rdf = generate_rules(fdf, scache, MIN_CONFIDENCE, MIN_LIFT) if not fdf.empty else pd.DataFrame()
        resultados[str(val)] = {'itemsets': len(fdf), 'reglas': len(rdf)}
    return resultados

if 'estrato' in df_limpio.columns:
    print('ECLAT por estrato:')
    display(pd.DataFrame(eclat_segmentado(df_limpio, 'estrato')).T)

if 'cluster_dbscan' in df_limpio.columns:
    print('ECLAT por cluster_dbscan:')
    display(pd.DataFrame(eclat_segmentado(df_limpio, 'cluster_dbscan')).T)
"""))

cells.append(md("""### Resumen ejecutivo — Fase 3

Se construyó la matriz transaccional One-Hot integrando factores sociodemográficos, `cluster_dbscan` y `target_alto_puntaje`. ECLAT extrajo itemsets frecuentes y reglas con soporte, confianza y lift. Las reglas con consecuente `target_alto_puntaje=1` describen condiciones asociadas a alto desempeño académico.
"""))

# --- Fase 4 ---
cells.append(md("""---
## Fase 4 — Minería de secuencias / series de tiempo
"""))

cells.append(code("""# Propósito: construir series temporales según rama A o B.
N_SEGMENTS = 5
SIGMA_MIN = 0.05
EPSILON_LC = 0.01
MAX_SERIES_DIST = 200

df_ts = df_limpio.dropna(subset=['puntaje']).copy()

if RAMA_TEMPORAL == 'A':
    df_ts = df_ts.dropna(subset=['fecha_realizacion'])
    series_por_id = (
        df_ts.sort_values(['id', 'fecha_realizacion'])
        .groupby('id')['puntaje']
        .apply(list)
        .reset_index()
        .rename(columns={'puntaje': 'serie_puntaje'})
    )
    series_por_id = series_por_id[series_por_id['serie_puntaje'].apply(len) >= 3]
    series_df = series_por_id.copy()
    print(f'Rama A: {len(series_df)} estudiantes con serie >= 3 puntos')
else:
    df_ts = df_ts.dropna(subset=['fecha_realizacion'])
    grp_col = 'cohorte' if 'cohorte' in df_ts.columns else 'programa_agrupado'
    series_ag = (
        df_ts.groupby([grp_col, 'fecha_realizacion'])['puntaje']
        .mean()
        .reset_index()
        .sort_values([grp_col, 'fecha_realizacion'])
    )
    series_df = (
        series_ag.groupby(grp_col)['puntaje']
        .apply(list)
        .reset_index()
        .rename(columns={'puntaje': 'serie_puntaje', grp_col: 'grupo'})
    )
    series_df = series_df[series_df['serie_puntaje'].apply(len) >= 3]
    series_df['id'] = series_df['grupo'].astype(str)
    print(f'Rama B: {len(series_df)} grupos ({grp_col}) con serie >= 3 puntos')

series_df['serie_paa'] = series_df['serie_puntaje'].apply(lambda s: paa(s, N_SEGMENTS))
series_df['secuencia_sax'] = series_df['serie_paa'].apply(sax)
display(series_df[['id', 'secuencia_sax']].head(10))
"""))

cells.append(code("""# Propósito: trayectorias y distribución SAX.
sample = series_df.head(15)
plt.figure(figsize=(10, 5))
for _, row in sample.iterrows():
    plt.plot(row['serie_puntaje'], alpha=0.5, linewidth=1)
plt.title('Trayectorias de puntaje académico (muestra)')
plt.xlabel('Índice temporal')
plt.ylabel('Puntaje')
plt.tight_layout()
plt.show()

sax_freq = series_df['secuencia_sax'].value_counts().head(15)
plt.figure(figsize=(10, 5))
sax_freq.plot(kind='barh', color='purple', alpha=0.8)
plt.title('Secuencias SAX más frecuentes')
plt.xlabel('Frecuencia')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
"""))

cells.append(code("""# Propósito: similitud entre trayectorias (PAA) y dendrograma.
n_use = min(MAX_SERIES_DIST, len(series_df))
sub_series = series_df.head(n_use).copy()
matrices_paa = np.vstack(sub_series['serie_paa'].values)
dist_matrix = pairwise_distances(matrices_paa, metric='euclidean')

plt.figure(figsize=(10, 8))
sns.heatmap(dist_matrix, cmap='coolwarm', xticklabels=False, yticklabels=False)
plt.title(f'Matriz de distancias euclidianas (PAA, n={n_use})')
plt.tight_layout()
plt.show()

if n_use >= 3:
    Z = linkage(dist_matrix, method='ward')
    plt.figure(figsize=(14, 6))
    dendrogram(Z, truncate_mode='level', p=5, no_labels=True)
    plt.title('Dendrograma de similitud de trayectorias académicas')
    plt.xlabel('Índice de serie')
    plt.ylabel('Distancia')
    plt.tight_layout()
    plt.show()
"""))

cells.append(code("""# Propósito: Lossy Counting sobre sub-secuencias SAX.
secuencias = series_df['secuencia_sax'].dropna().tolist()
stream_2 = extraer_subsecuencias(secuencias, 2)
stream_3 = extraer_subsecuencias(secuencias, 3)

frecuentes_2 = lossy_counting(stream_2, EPSILON_LC)
frecuentes_3 = lossy_counting(stream_3, EPSILON_LC)

n_total = len(series_df)
patrones_2 = {k: v / n_total for k, v in frecuentes_2.items() if v / n_total >= SIGMA_MIN}
patrones_3 = {k: v / n_total for k, v in frecuentes_3.items() if v / n_total >= SIGMA_MIN}

print('Patrones sub-secuencia longitud 2 (soporte >= SIGMA_MIN):')
for k, v in sorted(patrones_2.items(), key=lambda x: -x[1])[:15]:
    print(f'  {k}: {v:.2%}')

print('\\nPatrones sub-secuencia longitud 3:')
for k, v in sorted(patrones_3.items(), key=lambda x: -x[1])[:15]:
    print(f'  {k}: {v:.2%}')

if patrones_3:
    items = list(patrones_3.keys())[:12]
    vals = [patrones_3[k] for k in items]
    plt.figure(figsize=(10, 4))
    plt.barh(items, vals, color='darkorange')
    plt.xlabel('Soporte relativo')
    plt.title('Sub-secuencias SAX frecuentes (Lossy Counting)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()
"""))

cells.append(md("""### Resumen ejecutivo — Fase 4

Se construyeron series de `puntaje` según la rama temporal, se redujo dimensionalidad con PAA, se discretizó con SAX y se agruparon trayectorias similares mediante distancia euclidiana y clustering jerárquico. Lossy Counting identificó sub-secuencias SAX frecuentes (patrones de evolución del rendimiento).
"""))

# --- Cierre ---
cells.append(md("""---
## Conclusiones integradas del pipeline

1. **Preprocesamiento:** `df_limpio` unifica limpieza, imputación por regresión, validación y variables derivadas (`target_alto_puntaje`, escalamiento).
2. **DBSCAN:** segmentación de perfiles con métricas de calidad y detección de outliers (`ruido`).
3. **ECLAT:** reglas que conectan factores sociodemográficos, clusters y alto desempeño.
4. **Series de tiempo:** trayectorias SAX y patrones secuenciales frecuentes vía Lossy Counting.

**Coherencia:** `cluster_dbscan` y `target_alto_puntaje` enlazan clustering, reglas y (opcionalmente) interpretación temporal de trayectorias de puntaje.

---

### Bitácora final

| Fase | Estado |
|------|--------|
| Fase 0: Diagnóstico | COMPLETADO |
| Fase 1: Preprocesamiento | COMPLETADO |
| Fase 2: DBSCAN | COMPLETADO |
| Fase 3: ECLAT | COMPLETADO |
| Fase 4: Series de tiempo | COMPLETADO |
"""))

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3",
        },
        "language_info": {
            "name": "python",
            "version": "3.12.0",
        },
    },
    "cells": cells,
}

Path("main.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Notebook generado: {len(cells)} celdas")
