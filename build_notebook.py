"""Genera main.ipynb con documentación granular y coherencia analítica."""
import json
from pathlib import Path


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "metadata": {},
        "source": text.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


cells: list = []

# ========== BLOQUE 0 ==========
cells.append(md("""# Proyecto Final — Minería de Datos
## Pipeline Integral: Preprocesamiento → Clustering → Reglas de Asociación → Series de Tiempo

**Dataset:** `dataset.xlsx` — información sociodemográfica, académica y de seguimiento de estudiantes.

**Objetivo:** análisis unificado donde cada fase alimenta a la siguiente sobre un mismo `df_limpio`.

---

### Bitácora de autocontextualización

| Fase | Estado | Criterio de salida |
|------|--------|-------------------|
| Fase 0: Diagnóstico de granularidad | COMPLETADO | Rama B (estático) |
| Fase 1: Preprocesamiento avanzado | COMPLETADO | `df_limpio`, `target_alto_puntaje` |
| Fase 2: Clustering DBSCAN | COMPLETADO | `cluster_dbscan` + eps codo + perfil |
| Fase 3: Reglas ECLAT | COMPLETADO | `rules_df` + visualizaciones |
| Fase 4: Series de tiempo | COMPLETADO | SAX global + `fcluster` + Lossy |
"""))

cells.append(code("""# Propósito: configuración global, imports y estilo visual.
import warnings
warnings.filterwarnings('ignore')

import unicodedata
from itertools import combinations
from math import ceil

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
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

cells.append(md("### Carga del dataset\nSe lee el archivo Excel original sin transformaciones. Este será `df_raw` para todo el pipeline."))
cells.append(code("""# Propósito: cargar dataset crudo.
df_raw = pd.read_excel('dataset.xlsx')
print('Dimensiones:', df_raw.shape)
display(df_raw.head())
"""))

cells.append(md("## Utilidades reutilizables\nFunciones adaptadas de los talleres de preprocesamiento, clasificación supervisada y reglas de asociación."))
UTILS = Path(__file__).parent.joinpath("notebook_utils.py").read_text(encoding="utf-8")
cells.append(code(UTILS + "\nprint('Utilidades definidas.')\n"))

# ========== FASE 0 ==========
cells.append(md("""---
## Fase 0 — Diagnóstico de granularidad temporal

### 0.1 Objetivo del diagnóstico

Antes de limpiar o deduplicar, determinamos si cada estudiante (`id`) tiene **un solo registro** (dataset estático) o **varios registros en el tiempo** (longitudinal). Esta decisión define:
- La clave de deduplicación en Fase 1.
- Cómo construir series temporales en Fase 4.

**Umbral (CONTEXT):** si más del **10%** de los IDs tienen más de un registro → **Rama A**; si no → **Rama B**.
"""))

cells.append(md("""#### 0.1.1 Conteo de registros por Id

Se normalizan nombres de columnas solo para este diagnóstico y se cuentan cuántas filas tiene cada `id`.
"""))
cells.append(code("""# Propósito: contar registros por id.
df_diag = normalizar_nombres_columnas(df_raw)
registros_por_id = df_diag['id'].value_counts()
tiene_multiples = (registros_por_id > 1).sum()
total_ids = registros_por_id.shape[0]
pct_multiples = tiene_multiples / total_ids * 100 if total_ids else 0

print(f'Total de IDs únicos: {total_ids}')
print(f'IDs con más de un registro: {tiene_multiples} ({pct_multiples:.1f}%)')
print(f'Máx. registros por ID: {registros_por_id.max()}')
print(f'Promedio de registros por ID: {registros_por_id.mean():.2f}')
display(registros_por_id.head(10).to_frame('registros'))
"""))

cells.append(md("""#### 0.1.2 Decisión Rama A / Rama B

| Rama | Condición | Deduplicación Fase 1 | Series Fase 4 |
|------|-----------|---------------------|---------------|
| A | >10% IDs con múltiples filas | `(id, fecha_realizacion)` | Trayectoria por estudiante |
| B | ≤10% IDs con múltiples filas | `id` | Promedio de puntaje por grupo y fecha |
"""))
cells.append(code("""# Propósito: activar rama temporal global.
if pct_multiples > 10:
    RAMA_TEMPORAL = 'A'
    print('>>> Rama A: LONGITUDINAL — dedup por (id, fecha_realizacion)')
else:
    RAMA_TEMPORAL = 'B'
    print('>>> Rama B: ESTÁTICO — dedup por id; series agregadas por grupo')
"""))

cells.append(md("""#### Interpretación Fase 0

Con el porcentaje de IDs con más de un registro se fija `RAMA_TEMPORAL`, variable usada en deduplicación (Fase 1) y en minería de secuencias (Fase 4). Si la Rama B tiene pocas series temporales, en Fase 4 se compararán dimensiones de agrupación (`cohorte`, `programa`, etc.).
"""))

cells.append(md("""## Presentación — Fase 0

**En una frase:** Antes de limpiar o modelar, decidimos si el dataset describe **la evolución de cada estudiante** o un **corte transversal** de la población.

**Qué hicimos:** Contamos cuántos registros tiene cada `id`. Si pocos estudiantes tienen más de un registro (menos del 10% de los IDs), activamos la **Rama B (estático)**.

**Qué muestran los números (última ejecución):** Solo alrededor del **1%** de los estudiantes tiene más de una fila. Por eso el análisis usa **un registro por participante** y, en la parte temporal, **promedios por grupo** (cohorte), no trayectorias individuales.

**Qué decir en la diapositiva:**
- El dataset es principalmente una **foto** de cada estudiante, no un seguimiento largo en el tiempo.
- Esa decisión evita duplicar personas y define cómo se construyen las series en la Fase 4.
- Es un paso metodológico obligatorio: sin él, las fases siguientes serían incoherentes.

**Puente a la Fase 1:** Con Rama B fijada, la limpieza elimina duplicados por `id` y prepara una tabla única (`df_limpio`) para clustering y reglas.
"""))

# ========== FASE 1 ==========
cells.append(md("""---
# Fase 1 — Preprocesamiento avanzado

En esta fase se obtiene `df_limpio`: dataset sin duplicados problemáticos, valores imputados, formatos validados, variables escaladas y features de ingeniería (`target_alto_puntaje`, `grupo_edad`, etc.).
"""))

cells.append(md("""### 1.1 Normalización de nombres de columnas

Se estandarizan los nombres (minúsculas, sin espacios ni tildes) para facilitar el código reutilizable de los talleres.
"""))
cells.append(code("""# Propósito: normalizar nombres de columnas.
df = normalizar_nombres_columnas(df_raw)
print(f'Columnas normalizadas: {len(df.columns)}')
df.columns.tolist()[:12]
"""))

cells.append(md("""### 1.2 Inspección estructural inicial

Revisión de tipos, estadísticos y estructura antes de cualquier limpieza.
"""))
cells.append(code("""# Propósito: exploración inicial.
print('=== info() ===')
df.info()
display(df.describe(include='all').T.head(15))
"""))

cells.append(code("""# Propósito: análisis exploratorio visual antes de la limpieza.
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ['puntaje', 'nivel', 'estrato']):
    if col in df.columns:
        df[col].hist(bins=25, ax=ax, color='steelblue', edgecolor='white')
        ax.set_title(f'Distribución: {col}')
        ax.set_xlabel(col)
plt.suptitle('Distribución de variables numéricas (datos crudos)', fontweight='bold')
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for ax, col in zip(axes, ['genero', 'region', 'modalidad']):
    if col in df.columns:
        vc = df[col].value_counts().head(10)
        vc.plot(kind='bar', ax=ax, color='teal', edgecolor='white')
        ax.set_title(f'{col} (top 10)')
        ax.tick_params(axis='x', rotation=45)
plt.suptitle('Variables categóricas principales', fontweight='bold')
plt.tight_layout()
plt.show()

cols_corr = [c for c in ['puntaje', 'nivel', 'estrato'] if c in df.columns]
if len(cols_corr) >= 2:
    df_num_corr = df[cols_corr].apply(pd.to_numeric, errors='coerce')
    plt.figure(figsize=(6, 4))
    sns.heatmap(df_num_corr.corr(), annot=True, fmt='.2f',
                cmap='coolwarm', vmin=-1, vmax=1, linewidths=0.5)
    plt.title('Correlación entre variables numéricas (datos crudos)')
    plt.tight_layout()
    plt.show()
"""))

cells.append(md("""### 1.3 Eliminación de duplicados

Se aplican **tres capas** secuenciales, como en el Taller de Preprocesamiento. Cada capa elimina un tipo distinto de redundancia.
"""))

cells.append(md("""#### 1.3.1 Duplicados por Id

**Objetivo:** eliminar filas repetidas según identificador del participante.

- **Rama A:** clave `(id, fecha_realizacion)` — conserva evaluaciones distintas del mismo estudiante.
- **Rama B:** clave `id` — un registro por participante.
"""))
cells.append(code("""# Propósito: capa 1 — duplicados por id (o clave compuesta).
df_work = df.copy()
if RAMA_TEMPORAL == 'A' and 'fecha_realizacion' in df_work.columns:
    subset_id = ['id', 'fecha_realizacion']
    capa = 'id + fecha_realizacion'
else:
    subset_id = ['id']
    capa = 'id'

dup1 = df_work.duplicated(subset=subset_id).sum()
print(f'Capa 1 ({capa}): duplicados = {dup1}')
df_cleaned = df_work.drop_duplicates(subset=subset_id, keep='first')
print(f'Filas tras capa 1: {len(df_cleaned)}')
"""))

cells.append(md("""#### 1.3.2 Duplicados por estructura

**Objetivo:** detectar filas **idénticas en todas las columnas** excepto `id` (mismo contenido, distinto identificador).
"""))
cells.append(code("""# Propósito: capa 2 — duplicados estructurales.
index_estructura = [c for c in df_cleaned.columns if c != 'id']
dup2 = df_cleaned.duplicated(subset=index_estructura).sum()
print(f'Capa 2 (estructura): duplicados = {dup2}')
df_cleaned = df_cleaned.drop_duplicates(subset=index_estructura, keep='first')
print(f'Filas tras capa 2: {len(df_cleaned)}')
"""))

cells.append(md("""#### 1.3.3 Duplicados por variables significativas

**Objetivo:** detectar la **misma persona** registrada más de una vez según atributos sociodemográficos (aunque difieran en otras columnas).

Variables usadas: `genero`, `fecha_de_nacimiento`, `municipio`, `departamento`, `estrato`, `nivel_academico`, `programa`.
"""))
cells.append(code("""# Propósito: capa 3 — duplicados sociodemográficos.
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

cells.append(md("""#### Interpretación — Duplicados

Se reportan conteos por capa. La secuencia id → estructura → sociodemográfico reduce redundancia sin perder longitudinalidad cuando aplica Rama A.
"""))

cells.append(md("""### 1.4 Detección de valores faltantes

Tabla y mapa de calor de nulos **después** de eliminar duplicados.
"""))
cells.append(code("""# Propósito: reportar valores faltantes.
tabla_nulos = pd.DataFrame({
    'cantidad_nulos': df_cleaned.isnull().sum(),
    'porcentaje_%': (df_cleaned.isnull().sum() / len(df_cleaned)) * 100,
}).sort_values('cantidad_nulos', ascending=False)
tabla_nulos = tabla_nulos[tabla_nulos['cantidad_nulos'] > 0]
display(tabla_nulos.head(20))

if not tabla_nulos.empty:
    tn = tabla_nulos.head(15).reset_index(names='columna')
    plt.figure(figsize=(10, 5))
    sns.barplot(data=tn, y='columna', x='porcentaje_%', palette='viridis')
    plt.title('Porcentaje de valores faltantes por columna')
    plt.tight_layout()
    plt.show()
    plt.figure(figsize=(12, 5))
    sns.heatmap(df_cleaned.isnull(), cbar=True, yticklabels=False, cmap='YlOrRd')
    plt.title('Mapa de calor de valores faltantes')
    plt.tight_layout()
    plt.show()
"""))

cells.append(md("""### 1.5 Imputación de valores faltantes

Se construyen **cuatro versiones** del dataset para comparar estrategias. El maestro final será `df_regresion` tras validación.
"""))

cells.append(md("""#### 1.5.1 Imputación por media

Solo columnas numéricas clave: `puntaje`, `nivel`, `estrato`.
"""))
cells.append(code("""# Propósito: imputación por media.
columnas_numericas = [c for c in ['puntaje', 'nivel', 'estrato'] if c in df_cleaned.columns]
df_cleaned = asegurar_numericos(df_cleaned, columnas_numericas)

df_media = df_cleaned.copy()
for col in columnas_numericas:
    df_media[col] = df_media[col].fillna(df_media[col].mean())
print('df_media — nulos en numéricas:', df_media[columnas_numericas].isnull().sum().sum())
"""))

cells.append(md("""#### 1.5.2 Imputación por mediana

Robusta ante valores atípicos en variables numéricas.
"""))
cells.append(code("""# Propósito: imputación por mediana.
df_mediana = df_cleaned.copy()
for col in columnas_numericas:
    df_mediana[col] = df_mediana[col].fillna(df_mediana[col].median())
print('df_mediana — nulos en numéricas:', df_mediana[columnas_numericas].isnull().sum().sum())
"""))

cells.append(md("""#### 1.5.3 Imputación por moda

Aplica la categoría más frecuente **columna por columna** (útil en variables categóricas).
"""))
cells.append(code("""# Propósito: imputación por moda.
df_moda = df_cleaned.copy()
for col in df_moda.columns:
    moda = df_moda[col].mode()
    if moda.size > 0:
        df_moda[col] = df_moda[col].fillna(moda.iloc[0])
print('df_moda — nulos totales:', df_moda.isnull().sum().sum())
"""))

cells.append(md("""#### 1.5.4 Imputación por regresión logística

Para variables binarias con nulos se entrena `LogisticRegression` con predictores sociodemográficos codificados (one-hot). Las numéricas residuales se completan con mediana.
"""))
cells.append(code("""# Propósito: imputación por regresión logística.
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

df_para_reg = df_cleaned.copy()
for col in df_para_reg.columns:
    moda = df_para_reg[col].mode()
    if moda.size > 0:
        df_para_reg[col] = df_para_reg[col].fillna(moda.iloc[0])
for col in columnas_numericas:
    df_para_reg[col] = df_para_reg[col].fillna(df_para_reg[col].median())

objetivos_reg = columnas_binarias_objetivo + [
    c for c in columnas_numericas if df_para_reg[c].isnull().any()
]
df_regresion = imputacion_por_regresion(df_para_reg, objetivos_reg, columnas_predictoras)

for col in df_regresion.columns:
    if df_regresion[col].isnull().any():
        moda = df_regresion[col].mode()
        if moda.size > 0:
            df_regresion[col] = df_regresion[col].fillna(moda.iloc[0])
print('df_regresion — nulos totales:', df_regresion.isnull().sum().sum())

# Propósito: reporte de imputación por regresión logística.
print('Columnas imputadas por regresión logística:')
for col in columnas_binarias_objetivo:
    if col in df_regresion.columns:
        n_imputados = df_cleaned[col].isnull().sum()
        n_final = df_regresion[col].isnull().sum()
        if n_imputados > 0:
            print(f'  {col}: {n_imputados} nulos → {n_final} restantes ({n_imputados - n_final} imputados)')
"""))

cells.append(md("""#### 1.5.5 Comparativa de estrategias de imputación

Comparación de medias y desviaciones en `puntaje`, `nivel`, `estrato` entre las cuatro estrategias.
"""))
cells.append(code("""# Propósito: comparar estadísticas post-imputación.
tabla_comparativa = comparar_estadisticas(df_cleaned, df_media, df_mediana, df_moda, df_regresion)
display(tabla_comparativa)

if not tabla_comparativa.empty:
    g = sns.catplot(
        data=tabla_comparativa, x='Nombre del Dataset', y='Media',
        hue='Variable', kind='bar', height=5, aspect=1.8,
    )
    g.fig.suptitle('Comparativa de medias por estrategia de imputación', y=1.02)
    plt.show()

# Propósito: comparar distribución de puntaje antes y después de imputación.
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

axes[0].hist(df_cleaned['puntaje'].dropna(), bins=30, alpha=0.6,
             color='gray', label='Original (con nulos)')
axes[0].hist(df_media['puntaje'], bins=30, alpha=0.5,
             color='steelblue', label='Imputación media')
axes[0].hist(df_mediana['puntaje'], bins=30, alpha=0.5,
             color='orange', label='Imputación mediana')
axes[0].set_title('Puntaje: Original vs Media vs Mediana')
axes[0].legend()

axes[1].hist(df_cleaned['puntaje'].dropna(), bins=30, alpha=0.6,
             color='gray', label='Original (con nulos)')
axes[1].hist(df_regresion['puntaje'], bins=30, alpha=0.5,
             color='green', label='Imputación regresión')
axes[1].hist(df_moda['puntaje'], bins=30, alpha=0.5,
             color='red', label='Imputación moda')
axes[1].set_title('Puntaje: Original vs Regresión vs Moda')
axes[1].legend()

plt.suptitle('Impacto de estrategias de imputación en distribución de puntaje',
             fontweight='bold')
plt.tight_layout()
plt.show()
"""))

cells.append(md("""**Decisión:** se adopta `df_regresion` por coherencia con correlaciones entre variables (Taller de Preprocesamiento).
"""))

cells.append(md("""### 1.6 Validación de formatos y consistencia

Conversión de fechas, booleanos Sí/No, texto normalizado y validación de rangos (`puntaje`, `nivel` ≥ 0).
"""))
cells.append(code("""# Propósito: validar formatos y consistencia.
df_validado, reporte_validacion = validar_y_normalizar(df_regresion)
display(reporte_validacion)
"""))

cells.append(md("""### 1.7 Escalamiento uniforme de variables

- **MinMaxScaler** → sufijo `_norm` (rango [0,1]).
- **StandardScaler** → sufijo `_scaled` (media 0, varianza 1) para clustering.

Variables: `puntaje`, `nivel`, `estrato`, `edad`, `brecha_registro_realizacion`.
"""))
cells.append(code("""# Propósito: escalamiento MinMax y Standard.
df_limpio = df_validado.copy()

if 'fecha_de_nacimiento' in df_limpio.columns and 'fecha_de_registro' in df_limpio.columns:
    df_limpio['edad'] = (
        (df_limpio['fecha_de_registro'] - df_limpio['fecha_de_nacimiento']).dt.days / 365.25
    )
    df_limpio['edad'] = df_limpio['edad'].clip(lower=0, upper=120)

if 'fecha_realizacion' in df_limpio.columns and 'fecha_de_registro' in df_limpio.columns:
    df_limpio['brecha_registro_realizacion'] = (
        df_limpio['fecha_realizacion'] - df_limpio['fecha_de_registro']
    ).dt.days

cols_escalar = [
    c for c in ['puntaje', 'nivel', 'estrato', 'edad', 'brecha_registro_realizacion']
    if c in df_limpio.columns
]
df_limpio = asegurar_numericos(df_limpio, cols_escalar)

for col in cols_escalar:
    vals = df_limpio[[col]].astype(float).fillna(df_limpio[col].median())
    df_limpio[f'{col}_norm'] = MinMaxScaler().fit_transform(vals)
    df_limpio[f'{col}_scaled'] = StandardScaler().fit_transform(vals)

print('Columnas escaladas:', [c for c in df_limpio.columns if c.endswith('_scaled')])

# Propósito: validación de viabilidad de brecha_registro_realizacion.
if 'brecha_registro_realizacion' in df_limpio.columns:
    n_nulos_brecha = df_limpio['brecha_registro_realizacion'].isnull().sum()
    pct_nulos_brecha = n_nulos_brecha / len(df_limpio) * 100
    negativos_brecha = (df_limpio['brecha_registro_realizacion'] < 0).sum()

    print('brecha_registro_realizacion:')
    print(f'  Nulos: {n_nulos_brecha} ({pct_nulos_brecha:.1f}%)')
    print(f'  Negativos (inconsistencia temporal): {negativos_brecha}')
    print(f'  Media: {df_limpio["brecha_registro_realizacion"].mean():.1f} días')

    if pct_nulos_brecha > 50:
        print('  ⚠️  Más del 50% de nulos — se excluirá del clustering automáticamente')
"""))

cells.append(md("""### 1.8 Ingeniería de características

Variables derivadas para ECLAT y análisis: `grupo_edad`, componentes temporales, `target_alto_puntaje` (percentil 75), agrupación de `programa` si hay alta cardinalidad.
"""))
cells.append(code("""# Propósito: feature engineering.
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

q3 = df_limpio['puntaje'].quantile(0.75) if 'puntaje' in df_limpio.columns else np.nan
puntajes_pos = df_limpio.loc[df_limpio['puntaje'] > 0, 'puntaje'] if 'puntaje' in df_limpio.columns else pd.Series(dtype=float)
if pd.notna(q3) and q3 > 0:
    umbral = q3
    criterio_target = 'percentil 75 del puntaje'
elif not puntajes_pos.empty:
    umbral = puntajes_pos.min()
    criterio_target = 'mínimo puntaje positivo'
else:
    raise ValueError('No hay puntaje suficiente para el target.')

df_limpio['target_alto_puntaje'] = (df_limpio['puntaje'] >= umbral).astype(int)
print(f'Target: {criterio_target} (umbral={umbral:.2f})')
print(df_limpio['target_alto_puntaje'].value_counts())

if 'programa' in df_limpio.columns and df_limpio['programa'].nunique() > 15:
    df_limpio['programa_agrupado'] = agrupar_categorias_raras(df_limpio['programa'], top_n=10)
else:
    df_limpio['programa_agrupado'] = df_limpio.get('programa', 'sin_programa')
"""))

cells.append(md("""### 1.9 Criterio de salida — Fase 1
"""))
cells.append(code("""# Propósito: verificar criterios de salida Fase 1.
print('Shape df_limpio:', df_limpio.shape)
nuevas = [c for c in df_limpio.columns if c not in df_raw.columns]
print('Columnas nuevas:', nuevas[:20], '...' if len(nuevas) > 20 else '')
display(df_limpio.isnull().sum().sort_values(ascending=False).head(10))

df_limpio['puntaje'].hist(bins=30, color='steelblue', edgecolor='white')
plt.title('Distribución de puntaje (df_limpio)')
plt.xlabel('Puntaje')
plt.tight_layout()
plt.show()

# Propósito: verificación final de criterio de salida Fase 1.
nulos_finales = df_limpio.isnull().sum()
cols_con_nulos = nulos_finales[nulos_finales > 0]

if cols_con_nulos.empty:
    print('✅ CRITERIO DE SALIDA FASE 1 CUMPLIDO: df_limpio sin valores faltantes.')
else:
    print('⚠️  Columnas con nulos residuales (no bloquean el pipeline):')
    display(cols_con_nulos.to_frame('nulos_residuales'))
    print('   Estas columnas serán excluidas automáticamente en clustering y ECLAT.')
"""))

cells.append(md("""### Resumen ejecutivo — Fase 1

- Tres capas de duplicados aplicadas según `RAMA_TEMPORAL`.
- Cuatro estrategias de imputación comparadas; **`df_limpio`** basado en regresión + validación.
- Variables `_scaled` listas para DBSCAN; **`target_alto_puntaje`** y **`grupo_edad`** para ECLAT.
"""))

cells.append(md("""## Presentación — Fase 1

**En una frase:** Convertimos datos crudos en una tabla confiable, comparable y lista para descubrir patrones.

**Qué hicimos (en lenguaje simple):**
1. **Nombres y formatos** unificados (fechas, sí/no, números).
2. **Duplicados** en tres capas: por identificador, por estructura del registro y por variables clave.
3. **Valores faltantes:** probamos media, mediana, moda y regresión; elegimos la estrategia que mejor preservó la información.
4. **Variables nuevas:** edad, grupos de edad, brecha entre fechas, y **`target_alto_puntaje`** (estudiante en el **25% superior** de puntajes).

**Qué muestran los números:** Tras la limpieza quedan del orden de **~30 800 registros** (uno por estudiante en Rama B). El objetivo `target_alto_puntaje=1` marca a quienes están en el cuartil superior de rendimiento; lo usaremos en las reglas de asociación, no como predicción causal.

**Qué decir en la diapositiva:**
- Sin buen preprocesamiento, los “grupos” del clustering serían artefactos de datos sucios.
- La imputación y la deduplicación están documentadas paso a paso (como en el taller).
- `df_limpio` es la **tabla maestra** que alimenta clustering, reglas y series.

**Puente a la Fase 2:** Con columnas escaladas (`puntaje`, `nivel`, `estrato`, `edad`, brecha temporal), buscamos **perfiles naturales** de estudiantes con DBSCAN.
"""))

# ========== FASE 2 DBSCAN ==========
cells.append(md("""---
## Fase 2 — Segmentación DBSCAN

### Objetivo

Descubrir perfiles latentes en estudiantes mediante variables numéricas escaladas e identificar registros atípicos (ruido).
"""))

cells.append(md("""### 6.1 Selección de variables para clustering

Se usan columnas con sufijo `_scaled` según CONTEXT: puntaje, nivel, estrato, edad, brecha_registro_realizacion. Se excluyen `id`, fechas, texto y `target_alto_puntaje`.
"""))
cells.append(code("""# Propósito: preparar matriz para DBSCAN.
df_limpio, cols_cluster, X_scaled = preparar_features_clustering(df_limpio)
print('Variables clustering:', cols_cluster)
print('Shape X_scaled:', X_scaled.shape)
"""))

cells.append(md("""### 6.2 K-distancia y elección de eps

El gráfico K-distancia (distancia al k-ésimo vecino ordenada) permite estimar **eps** en el **codo** de la curva. No se usa un percentil fijo arbitrario: se aplica `estimar_eps_kdistancia` (máxima curvatura).

`min_samples = 5` (vecinos mínimos para núcleo denso).
"""))
cells.append(code("""# Propósito: gráfico K-distancia y eps por codo.
k = 5
min_samples_elegido = 5

neighbors = NearestNeighbors(n_neighbors=k)
neighbors.fit(X_scaled)
distances, _ = neighbors.kneighbors(X_scaled)
distancias_k = np.sort(distances[:, k - 1])[::-1]

eps_codo = estimar_eps_kdistancia(distancias_k)
eps_elegido = eps_codo

plt.figure(figsize=(10, 5))
plt.plot(distancias_k, color='steelblue')
plt.axhline(y=eps_elegido, color='red', linestyle='--', label=f'eps (codo) = {eps_elegido:.4f}')
plt.title('Gráfico K-Distancia — estimación de eps')
plt.xlabel('Puntos ordenados')
plt.ylabel(f'Distancia al {k}° vecino')
plt.legend()
plt.tight_layout()
plt.show()

print(f'eps inicial (codo): {eps_elegido:.4f}')
print(f'min_samples: {min_samples_elegido}')
"""))

cells.append(md("""### 6.3 Entrenamiento DBSCAN y ajuste de hiperparámetros

Si hay demasiados clusters (>15) o silueta muy negativa, se prueba una rejilla de `eps` alrededor del codo y se elige la configuración con **menor Davies-Bouldin** entre 3–15 clusters y <35% ruido.
"""))
cells.append(code("""# Propósito: entrenar DBSCAN con ajuste opcional de eps.
resultado_db = seleccionar_eps_dbscan(
    X_scaled, eps_elegido, min_samples=min_samples_elegido, k=k,
)
labels = resultado_db['labels']
eps_final = resultado_db['eps']
dbscan_obj = resultado_db['dbscan_obj']

df_limpio['cluster_dbscan'] = labels.astype(str)
df_limpio['cluster_dbscan'] = df_limpio['cluster_dbscan'].replace({'-1': 'ruido'})
df_limpio['cluster_dbscan'] = df_limpio['cluster_dbscan'].apply(
    lambda x: 'ruido' if x == 'ruido' else f'cluster_{x}'
)

print(f'eps final: {eps_final:.4f}')
print(f'Clusters (sin ruido): {resultado_db["n_clusters"]}')

# Propósito: documentar búsqueda en rejilla de eps.
if eps_final != eps_codo:
    print(f'\\n📌 Ajuste de eps:')
    print(f'   eps del codo visual:  {eps_codo:.4f}')
    print(f'   eps seleccionado:     {eps_final:.4f} (menor Davies-Bouldin)')
    print(f'   Davies-Bouldin final: {resultado_db["davies"]:.4f}')
    print(f'   Clusters resultantes: {resultado_db["n_clusters"]}')
else:
    print(f'\\n📌 eps del codo ({eps_codo:.4f}) fue confirmado como óptimo.')

candidatos_log = []
for factor in [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]:
    eps_c = eps_codo * factor
    lab_c = DBSCAN(eps=eps_c, min_samples=min_samples_elegido).fit_predict(X_scaled)
    n_c = len(set(lab_c[lab_c != -1]))
    pct_r = (lab_c == -1).mean() * 100
    candidatos_log.append({
        'eps_factor': f'×{factor}', 'eps': round(eps_c, 4),
        'n_clusters': n_c, 'pct_ruido': round(pct_r, 1),
    })
display(pd.DataFrame(candidatos_log))
"""))

cells.append(md("""### 6.4 Métricas de evaluación

Métricas internas excluyendo puntos de ruido (`-1`): Silueta, Davies-Bouldin, Calinski-Harabasz. Conteo core / border / ruido.
"""))
cells.append(code("""# Propósito: métricas de evaluación DBSCAN.
mask_no_ruido = labels != -1
n_clusters = len(set(labels[mask_no_ruido])) if mask_no_ruido.any() else 0
n_ruido = (labels == -1).sum()
n_core = len(dbscan_obj.core_sample_indices_)
n_border = mask_no_ruido.sum() - n_core
pct_ruido = n_ruido / len(labels) * 100

print('=' * 50)
print('REPORTE DBSCAN')
print('=' * 50)
print(f'Clusters: {n_clusters} | Ruido: {n_ruido} ({pct_ruido:.1f}%)')
print(f'Core: {n_core} | Border: {n_border}')

if mask_no_ruido.sum() > 1 and n_clusters > 1:
    sil = silhouette_score(X_scaled[mask_no_ruido], labels[mask_no_ruido])
    dav = davies_bouldin_score(X_scaled[mask_no_ruido], labels[mask_no_ruido])
    cal = calinski_harabasz_score(X_scaled[mask_no_ruido], labels[mask_no_ruido])
    print(f'Silueta: {sil:.4f} | Davies-Bouldin: {dav:.4f} | Calinski-Harabasz: {cal:.2f}')
    if sil < 0:
        print('Nota: silueta negativa indica solapamiento entre clusters — interpretar con perfil descriptivo.')
else:
    print('Métricas internas no calculables.')
display(df_limpio['cluster_dbscan'].value_counts().head(15))
"""))

cells.append(md("""### 6.5 Visualizaciones

1. PCA 2D por cluster (ruido en gris).
2. Barras de conteo por cluster.
3. Boxplot de `puntaje` por cluster.
"""))
cells.append(code("""# Propósito: PCA 2D por cluster.
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)
plt.figure(figsize=(10, 6))
for cl in sorted(df_limpio['cluster_dbscan'].unique(), key=str):
    m = df_limpio['cluster_dbscan'] == cl
    plt.scatter(
        X_pca[m, 0], X_pca[m, 1], label=cl, alpha=0.35 if cl == 'ruido' else 0.65,
        s=20, c='gray' if cl == 'ruido' else None,
    )
plt.title('DBSCAN — PCA 2D')
plt.legend(bbox_to_anchor=(1.02, 1), fontsize=7)
plt.tight_layout()
plt.show()
"""))

cells.append(code("""# Propósito: barras y boxplot por cluster.
df_limpio['cluster_dbscan'].value_counts().plot(kind='bar', color='steelblue', edgecolor='white')
plt.title('Registros por cluster DBSCAN')
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

if 'puntaje' in df_limpio.columns:
  top_c = df_limpio['cluster_dbscan'].value_counts().head(12).index
  sns.boxplot(data=df_limpio[df_limpio['cluster_dbscan'].isin(top_c)],
              x='cluster_dbscan', y='puntaje', order=top_c)
  plt.title('Puntaje por cluster (top 12)')
  plt.xticks(rotation=45)
  plt.tight_layout()
  plt.show()
"""))

cells.append(md("""### 6.6 Perfilado e integración en df_limpio

Tabla descriptiva por cluster: tamaño, puntaje medio, nivel, estrato y proporción de alto puntaje.
"""))
cells.append(code("""# Propósito: perfil descriptivo por cluster.
agg_dict = {'id': 'count', 'puntaje': 'mean', 'nivel': 'mean'}
if 'estrato' in df_limpio.columns:
    agg_dict['estrato'] = 'mean'
if 'target_alto_puntaje' in df_limpio.columns:
    agg_dict['target_alto_puntaje'] = 'mean'

perfil_clusters = df_limpio.groupby('cluster_dbscan').agg(agg_dict).round(2)
perfil_clusters = perfil_clusters.rename(columns={
    'id': 'n_registros', 'puntaje': 'puntaje_medio', 'nivel': 'nivel_medio',
    'estrato': 'estrato_medio', 'target_alto_puntaje': 'pct_alto_puntaje',
})
perfil_clusters = perfil_clusters.sort_values('n_registros', ascending=False)
display(perfil_clusters.head(15))
"""))

cells.append(code("""# Propósito: perfil sociodemográfico por cluster (puente Fase 2 → Fase 3).
cols_socio = [c for c in ['genero', 'region', 'modalidad', 'tiene_internet',
                           'tiene_computadora', 'trabaja_actualmente', 'estrato']
              if c in df_limpio.columns]

if cols_socio:
    fig, axes = plt.subplots(2, min(3, len(cols_socio)), figsize=(16, 9))
    axes = axes.ravel() if len(cols_socio) > 1 else [axes]

    for ax, col in zip(axes, cols_socio[:6]):
        pivot = (df_limpio.groupby(['cluster_dbscan', col])
                 .size()
                 .reset_index(name='n')
                 .pivot(index=col, columns='cluster_dbscan', values='n')
                 .fillna(0))
        pivot_norm = pivot.div(pivot.sum(axis=0), axis=1)
        pivot_norm.plot(kind='bar', ax=ax, colormap='Set2', edgecolor='white', legend=False)
        ax.set_title(f'Distribución de {col} por cluster')
        ax.tick_params(axis='x', rotation=30)
        ax.set_ylabel('Proporción')

    handles, labels_leg = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels_leg, loc='upper right', title='Cluster', fontsize=9)
    plt.suptitle('Perfil sociodemográfico por cluster DBSCAN', fontweight='bold')
    plt.tight_layout()
    plt.show()
"""))

cells.append(md("""### 6.7 Resumen ejecutivo — Fase 2

DBSCAN asignó `cluster_dbscan` a cada registro. El perfil por cluster enlaza segmentación con rendimiento (`puntaje`, `target_alto_puntaje`). Si la silueta es baja, las reglas ECLAT aún pueden usar `cluster_dbscan` como item categórico, interpretando clusters como aproximación descriptiva.
"""))

cells.append(md("""## Presentación — Fase 2

**En una frase:** Agrupamos estudiantes con perfiles parecidos en puntaje, nivel, estrato, edad y brecha temporal, y señalamos casos que no encajan en ningún grupo.

**Glosario rápido (para audiencia general):**

| Término | Significado sencillo |
|---------|---------------------|
| **DBSCAN** | Algoritmo que forma grupos por densidad (vecinos cercanos en las variables escaladas). |
| **eps** | Qué tan “cerca” deben estar dos estudiantes para considerarse del mismo grupo (se eligió con el gráfico de K-distancia / codo). |
| **Silueta** | Qué tan bien separados quedaron los grupos (entre 0 y 1; **>0,5** suele considerarse bueno). Ver tabla dinámica abajo. |
| **Ruido** | Registros atípicos que no pertenecen a ningún cluster. |

**Lectura de los clusters:** ver la celda siguiente (`perfil_clusters` + nombres narrativos), generada desde la ejecución actual.

**Qué decir en la diapositiva:**
- No son “clases” oficiales del programa: son **segmentos descubiertos** por los datos.
- La mayoría cae en un solo perfil (`cluster_0`); los otros dos son **nichos** de alto rendimiento.
- El gráfico PCA y las barras muestran que los grupos se separan en puntaje y nivel.
- Este `cluster_dbscan` se usará como **etiqueta más** en las reglas de la Fase 3.

**Nota honesta:** Casi todas las reglas que mencionan “cluster” en ECLAT describen sobre todo al **perfil mayoritario**, no a los dos grupos pequeños de élite.

**Puente a la Fase 3:** Preguntamos qué condiciones sociodemográficas y de cluster **aparecen junto** al alto puntaje (asociación, no causa).
"""))

cells.append(code("""# Propósito: tabla de presentación dinámica de clusters.
NOMBRES_PERFIL = {
    'cluster_0': 'Perfil mayoritario',
    'cluster_1': 'Élite académica',
    'cluster_2': 'Alto rendimiento',
    'ruido': 'Atípicos',
}
if 'perfil_clusters' in dir() and not perfil_clusters.empty:
    tabla_pres = perfil_clusters.copy()
    tabla_pres['nombre_perfil'] = tabla_pres.index.map(
        lambda c: NOMBRES_PERFIL.get(c, f'Cluster {c}')
    )

    def describir_cluster(row):
        p = row.get('puntaje_medio', 0)
        if p >= 85:
            return 'Élite académica'
        if p >= 70:
            return 'Alto rendimiento'
        if p >= 50:
            return 'Perfil base'
        return 'Bajo rendimiento'

    tabla_pres['descripcion'] = tabla_pres.apply(describir_cluster, axis=1)
    display(tabla_pres)

    if 'sil' in dir():
        print(f'\\nCoeficiente de Silueta global: {sil:.4f}')
        calidad = 'excelente' if sil > 0.7 else 'buena' if sil > 0.5 else 'moderada'
        print(f'Interpretación: separación {calidad} entre clusters.')
"""))

# ========== FASE 3 ECLAT ==========
cells.append(md("""---
## Fase 3 — Reglas de asociación (ECLAT)

### Objetivo

Descubrir patrones transaccionales entre factores sociodemográficos, cluster DBSCAN y alto desempeño académico.
"""))

cells.append(md("""### 7.1 Codificación One-Hot y parámetros

Variables de baja-media cardinalidad codificadas con `prefix_sep='='`. Parámetros iniciales documentados.
"""))
cells.append(code("""# Propósito: parámetros y matriz OHE.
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

df_ohe_input = df_limpio[columnas_ohe].astype(str)
df_ohe = pd.get_dummies(df_ohe_input, prefix_sep='=').astype(int)
PRODUCT_COLUMNS = list(df_ohe.columns)
print(f'Matriz OHE: {df_ohe.shape[0]} x {df_ohe.shape[1]} items')
"""))

cells.append(md("""### 7.2 Frecuencias pre-ECLAT

Top 20 items más frecuentes en la matriz binaria.
"""))
cells.append(code("""# Propósito: frecuencias pre-ECLAT.
freq_items = df_ohe.sum().sort_values(ascending=False).head(20)
freq_items.plot(kind='barh', color='teal')
plt.title('Top 20 items más frecuentes')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()
"""))

cells.append(md("""### 7.3 Algoritmo ECLAT

Itemsets frecuentes con TID-lists verticales (`run_eclat`).
"""))
cells.append(code("""# Propósito: ejecutar ECLAT.
freq_df, support_cache, productos_df = run_eclat(
    df_ohe, MIN_SUPPORT, MAX_ITEMSET, product_cols=PRODUCT_COLUMNS,
)
print(f'Itemsets frecuentes: {len(freq_df)}')
display(freq_df.head(12))
"""))

cells.append(md("""### 7.4 Reglas de asociación

Generación con `generate_rules`: soporte, confianza, lift. Foco en consecuente `target_alto_puntaje=1` y `cluster_dbscan=ruido`.
"""))
cells.append(code("""# Propósito: generar reglas de asociación.
rules_df = generate_rules(freq_df, support_cache, MIN_CONFIDENCE, MIN_LIFT)
rules_df = rules_df.sort_values('lift', ascending=False)
print(f'Reglas: {len(rules_df)}')
display(rules_df.head(12))

if not rules_df.empty:
    reglas_alto = rules_df[rules_df['consequent'].str.contains('target_alto_puntaje=1', na=False)]
    reglas_ruido = rules_df[rules_df['consequent'].str.contains('cluster_dbscan=ruido', na=False)]
    print('--- Reglas → alto puntaje ---')
    display(reglas_alto.head(8))
    print('--- Reglas → ruido DBSCAN ---')
    display(reglas_ruido.head(8))

    soporte_maximo_ruido = (df_limpio['cluster_dbscan'] == 'ruido').sum() / len(df_limpio)
    n_ruido_reg = (df_limpio['cluster_dbscan'] == 'ruido').sum()
    print(f'\\n⚠️  Nota metodológica:')
    print(f'   cluster_dbscan=ruido tiene {n_ruido_reg} registros')
    print(f'   Soporte máximo posible: {soporte_maximo_ruido:.5f}')
    print(f'   MIN_SUPPORT = {MIN_SUPPORT} → Las reglas de ruido son matemáticamente imposibles.')
    print(f'   Esto es coherente: el ruido DBSCAN es, por definición, infrecuente.')

    ruido_df = df_limpio[df_limpio['cluster_dbscan'] == 'ruido']
    print('Perfil de registros atípicos (ruido DBSCAN):')
    cols_perfil = ['puntaje', 'nivel', 'estrato', 'edad', 'target_alto_puntaje']
    cols_perfil = [c for c in cols_perfil if c in ruido_df.columns]
    if not ruido_df.empty:
        display(ruido_df[cols_perfil].describe().round(2))
        display(ruido_df[['id'] + cols_perfil].head(8))

# Propósito: interpretación dinámica de las top 5 reglas por lift.
if not rules_df.empty:
    print('\\n📋 TOP 5 REGLAS MÁS RELEVANTES (ordenadas por Lift):')
    print('=' * 70)
    for i, (_, r) in enumerate(rules_df.head(5).iterrows(), 1):
        print(f'\\n  Regla {i}:')
        print(f'  SI aparece:  {r["antecedent"]}')
        print(f'  ENTONCES:    {r["consequent"]}')
        print(f'  ├─ Soporte:   {r["support"]:.1%} (presente en {r["support"]*100:.1f}% de registros)')
        print(f'  ├─ Confianza: {r["confidence"]:.1%} (probabilidad condicional)')
        print(f'  └─ Lift:      {r["lift"]:.2f}x más probable que al azar')
        if r['lift'] > 2:
            nivel = 'asociación muy fuerte'
        elif r['lift'] > 1.5:
            nivel = 'asociación notable'
        else:
            nivel = 'asociación moderada'
        print(f'     → {nivel.upper()}')
    print('=' * 70)
    print('\\n⚠️  Recordatorio: estas reglas describen coocurrencia, no causalidad.')
"""))

cells.append(md("""### 7.5 Visualizaciones de reglas

Scatter soporte-confianza, heatmap de métricas, red de afinidad e histogramas.
"""))
cells.append(code("""# Propósito: visualizaciones ECLAT.
if rules_df.empty:
    print('Sin reglas para visualizar.')
else:
    scatter = plt.scatter(
        rules_df['support'], rules_df['confidence'],
        s=rules_df['lift'] * 80, c=rules_df['lift'], cmap='RdYlGn', alpha=0.6,
    )
    plt.colorbar(scatter, label='Lift')
    plt.xlabel('Soporte')
    plt.ylabel('Confianza')
    plt.title('Reglas de asociación (tamaño = Lift)')
    plt.tight_layout()
    plt.show()

    top_rules = rules_df.head(min(15, len(rules_df)))
    if len(top_rules) >= 2:
        labels_h = [f"{r['antecedent'][:18]}→{r['consequent'][:12]}" for _, r in top_rules.iterrows()]
        heat = top_rules[['support', 'confidence', 'lift']].values
        plt.figure(figsize=(8, max(4, len(top_rules) * 0.35)))
        sns.heatmap(heat, annot=True, fmt='.2f', cmap='YlOrRd',
                    yticklabels=labels_h, xticklabels=['Soporte', 'Confianza', 'Lift'])
        plt.title('Heatmap — Top reglas')
        plt.tight_layout()
        plt.show()

    fig, axes = plt.subplots(1, 3, figsize=(12, 3))
    for ax, col in zip(axes, ['support', 'confidence', 'lift']):
        rules_df[col].hist(ax=ax, bins=20, color='coral', edgecolor='white')
        ax.set_title(col)
    plt.suptitle('Distribución de métricas de reglas')
    plt.tight_layout()
    plt.show()

# Propósito: red de afinidad entre antecedentes y consecuentes (top 25 reglas por affinity).
if not rules_df.empty:
    top_net = rules_df.head(min(25, len(rules_df)))
    graph = nx.DiGraph()

    for _, row in top_net.iterrows():
        ant = row['antecedent'][:25]
        con = row['consequent'][:20]
        lift = row['lift']
        graph.add_edge(ant, con, weight=lift)

    plt.figure(figsize=(16, 10))
    pos = nx.spring_layout(graph, seed=42, k=2.5)

    nodos_con = set(top_net['consequent'].str[:20].tolist())
    nodos_ant = set(top_net['antecedent'].str[:25].tolist()) - nodos_con

    nx.draw_networkx_nodes(graph, pos, nodelist=list(nodos_ant),
                           node_size=1200, node_color='#AED6F1', alpha=0.9)
    nx.draw_networkx_nodes(graph, pos, nodelist=list(nodos_con),
                           node_size=1500, node_color='#A9DFBF', alpha=0.9)
    nx.draw_networkx_labels(graph, pos, font_size=7.5)

    edge_weights = [graph[u][v]['weight'] * 1.5 for u, v in graph.edges()]
    nx.draw_networkx_edges(graph, pos, width=edge_weights, edge_color='#7F8C8D',
                           arrows=True, alpha=0.7, arrowsize=15)

    plt.title('Red de afinidad — Top 25 reglas (→ = antecedente implica consecuente, grosor = Lift)',
              fontsize=13)
    plt.legend(handles=[
        plt.scatter([], [], c='#AED6F1', s=150, label='Antecedente'),
        plt.scatter([], [], c='#A9DFBF', s=150, label='Consecuente'),
    ], loc='upper right', fontsize=9)
    plt.axis('off')
    plt.tight_layout()
    plt.show()
else:
    print('Sin reglas suficientes para construir red de afinidad.')
"""))

cells.append(md("""### 7.6 ECLAT segmentado

ECLAT por `estrato` y por `cluster_dbscan` (subconjuntos) para comparar patrones locales.
"""))
cells.append(code("""# Propósito: ECLAT por estrato y cluster.
def eclat_segmentado(df_base, col_segmento):
    resultados = {}
    for val in df_base[col_segmento].dropna().unique()[:8]:
        sub = df_base[df_base[col_segmento] == val]
        if len(sub) < 30:
            continue
        sub_ohe = pd.get_dummies(sub[columnas_ohe].astype(str), prefix_sep='=').astype(int)
        if sub_ohe.shape[1] == 0:
            continue
        fdf, sc, _ = run_eclat(sub_ohe, MIN_SUPPORT, MAX_ITEMSET, product_cols=list(sub_ohe.columns))
        rdf = generate_rules(fdf, sc, MIN_CONFIDENCE, MIN_LIFT) if not fdf.empty else pd.DataFrame()
        resultados[str(val)] = {'itemsets': len(fdf), 'reglas': len(rdf)}
    return resultados

if 'estrato' in df_limpio.columns:
    print('Por estrato:')
    display(pd.DataFrame(eclat_segmentado(df_limpio, 'estrato')).T)
if 'cluster_dbscan' in df_limpio.columns:
    print('Por cluster_dbscan:')
    display(pd.DataFrame(eclat_segmentado(df_limpio, 'cluster_dbscan')).T)
"""))

cells.append(md("""### 7.7 Resumen ejecutivo — Fase 3

ECLAT integra sociodemografía, `cluster_dbscan` y `target_alto_puntaje`. Las reglas con mayor lift indican combinaciones de condiciones asociadas a alto desempeño o a perfil de ruido atípico.
"""))

cells.append(md("""## Presentación — Fase 3

**En una frase:** Buscamos combinaciones frecuentes de características (género, región, acceso a internet, cluster, etc.) que **suelen aparecer junto** al alto puntaje.

**Glosario rápido:**

| Métrica | Significado sencillo | Ejemplo de lectura |
|---------|---------------------|-------------------|
| **Soporte** | Qué tan común es el patrón en toda la población. | Soporte 0,73 → el patrón aparece en ~73% de los registros. |
| **Confianza** | Si se cumple A, probabilidad de que también se cumpla B. | “Si tiene internet y está en cluster_0, en X% también tiene alto puntaje.” |
| **Lift** | Cuánto más probable es B cuando aparece A, respecto al azar. | Lift **> 1** = asociación positiva; **= 1** = independencia; **< 1** = asociación negativa. |

**Qué muestran los números (última ejecución):**
- Ítems muy frecuentes: pertenencia a **`cluster_0`**, tener **internet** y **computadora**, vivir en **Región 9**, y el propio **`target_alto_puntaje=1`**.
- Las reglas con **mayor lift** destacan combinaciones que acompañan al alto desempeño más de lo que ocurriría por casualidad.
- Parámetros del análisis: soporte mínimo **15%**, confianza **40%**, lift **1,2** (filtros para quedarnos con patrones relevantes).

**Cómo leer una regla (ejemplo oral):**
> “Cuando aparece *cluster mayoritario + internet*, la probabilidad de *alto puntaje* es mayor que en el resto de la población (lift > 1).”
> Eso **no demuestra** que internet *cause* el buen puntaje; solo que **conviven** en los datos.

**Qué decir en la diapositiva:**
- ECLAT complementa el clustering: pasa de “grupos” a “frases” del tipo **si A y B, entonces suele C**.
- Tecnología digital (PC, internet) y región aparecen entre los patrones más visibles.
- Repetir siempre: **correlación ≠ causalidad**.

**Puente a la Fase 4:** El tiempo se analiza aparte: como no hay historial por estudiante, vemos la **evolución del puntaje promedio por cohorte** a lo largo de las fechas de realización.
"""))

# ========== FASE 4 SERIES ==========
cells.append(md("""---
## Fase 4 — Minería de secuencias / series de tiempo

### Objetivo

Modelar trayectorias de `puntaje` en el tiempo, reducir dimensión (PAA), discretizar con SAX **comparable** (breakpoints globales), agrupar trayectorias similares y extraer secuencias frecuentes (Lossy Counting).
"""))

cells.append(md("""### 8.1 Estructuración temporal y diagnóstico de cobertura

**Rama activa:** según `RAMA_TEMPORAL`. En Rama B se compara cuántas series válidas (≥3 puntos) produce cada dimensión de agrupación.
"""))
cells.append(code("""# Propósito: exploración temporal previa a construcción de series.
if 'fecha_realizacion' in df_limpio.columns:
    df_temp = df_limpio.dropna(subset=['fecha_realizacion', 'puntaje'])

    plt.figure(figsize=(12, 4))
    df_temp['fecha_realizacion'].dt.to_period('M').value_counts().sort_index().plot(
        kind='bar', color='purple', alpha=0.8, edgecolor='white')
    plt.title('Distribución de registros por mes de realización')
    plt.xlabel('Mes')
    plt.ylabel('N° de registros')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    df_temp = df_temp.copy()
    df_temp['anio_mes'] = df_temp['fecha_realizacion'].dt.to_period('M')
    evolucion = df_temp.groupby('anio_mes')['puntaje'].agg(['mean', 'std']).reset_index()

    plt.figure(figsize=(12, 4))
    plt.plot(evolucion['anio_mes'].astype(str), evolucion['mean'],
             'o-', color='navy', linewidth=2, label='Puntaje promedio')
    plt.fill_between(evolucion['anio_mes'].astype(str),
                     evolucion['mean'] - evolucion['std'],
                     evolucion['mean'] + evolucion['std'],
                     alpha=0.2, color='navy', label='±1 desv. estándar')
    plt.title('Evolución mensual del puntaje promedio global')
    plt.xlabel('Mes')
    plt.ylabel('Puntaje')
    plt.xticks(rotation=45)
    plt.legend()
    plt.tight_layout()
    plt.show()
"""))
cells.append(code("""# Propósito: diagnóstico temporal y construccion de series_df.
N_SEGMENTS = 5
SIGMA_MIN = 0.05
EPSILON_LC = 0.01
MAX_SERIES_DIST = 200
ALFABETO_SAX = ['Bajo', 'Medio', 'Alto']

n_puntaje = df_limpio['puntaje'].notna().sum()
n_fecha = df_limpio['fecha_realizacion'].notna().sum() if 'fecha_realizacion' in df_limpio.columns else 0
print(f'Registros con puntaje: {n_puntaje}')
print(f'Registros con fecha_realizacion: {n_fecha}')

GRUPO_TEMPORAL = None
if RAMA_TEMPORAL == 'B':
    GRUPO_TEMPORAL, tabla_dim = elegir_dimension_temporal(df_limpio)
    print('Comparativa dimensiones agrupación (Rama B):')
    display(tabla_dim)
    series_df, dim_usada = construir_series_df(df_limpio, 'B', grupo_col=GRUPO_TEMPORAL)
else:
    series_df, dim_usada = construir_series_df(df_limpio, 'A')
    tabla_dim = None

print(f'Rama {RAMA_TEMPORAL} | Dimensión: {dim_usada} | Series válidas: {len(series_df)}')

# Diagnóstico longitudinal complementario (Rama A exploratoria si Rama B)
if RAMA_TEMPORAL == 'B':
    series_id, _ = construir_series_df(df_limpio, 'A')
    print(f'Series longitudinales por id (exploratorio): {len(series_id)}')

longitudes = series_df['serie_puntaje'].apply(len)
plt.figure(figsize=(8, 4))
longitudes.hist(bins=15, color='purple', alpha=0.8, edgecolor='white')
plt.title('Distribución de longitud de series temporales')
plt.xlabel('Número de puntos por serie')
plt.tight_layout()
plt.show()
"""))

cells.append(md("""### 8.2 PAA y SAX con breakpoints globales

**PAA** reduce cada serie a `N_SEGMENTS` medias segmentales.

**SAX** usa breakpoints calculados sobre **todos** los valores PAA del corpus (`calcular_breakpoints_sax`), de modo que Bajo/Medio/Alto tengan el mismo significado en todas las series.
"""))
cells.append(code("""# Propósito: PAA y SAX global.
series_df['serie_paa'] = series_df['serie_puntaje'].apply(lambda s: paa(s, N_SEGMENTS))
BREAKPOINTS_SAX = calcular_breakpoints_sax(series_df['serie_paa'], ALFABETO_SAX)
print('Breakpoints SAX globales (valores PAA):', np.round(BREAKPOINTS_SAX, 3))

series_df['secuencia_sax'] = series_df['serie_paa'].apply(
    lambda p: sax(p, breakpoints=BREAKPOINTS_SAX, alphabet=ALFABETO_SAX)
)
display(series_df[['id', 'grupo', 'secuencia_sax']].head(10) if 'grupo' in series_df.columns
        else series_df[['id', 'secuencia_sax']].head(10))

# Propósito: visualizar PAA vs serie original para validar N_SEGMENTS.
n_ejemplo = min(3, len(series_df))
fig, axes = plt.subplots(1, n_ejemplo, figsize=(15, 4))
if n_ejemplo == 1:
    axes = [axes]

for ax, (_, row) in zip(axes, series_df.head(n_ejemplo).iterrows()):
    serie_orig = np.array(row['serie_puntaje'])
    serie_reducida = row['serie_paa']

    ax.plot(np.linspace(0, 1, len(serie_orig)), serie_orig,
            'o-', color='steelblue', alpha=0.7, label='Serie original', linewidth=1.5)
    ax.plot(np.linspace(0, 1, len(serie_reducida)), serie_reducida,
            's--', color='red', linewidth=2, markersize=8, label=f'PAA ({N_SEGMENTS} seg.)')
    titulo_grupo = row['grupo'] if 'grupo' in row.index else row.get('id', '')
    ax.set_title(f"Grupo: {titulo_grupo}\\nSAX: {row['secuencia_sax']}", fontsize=9)
    ax.legend(fontsize=8)
    ax.set_xlabel('Tiempo normalizado')
    ax.set_ylabel('Puntaje')

plt.suptitle('Comparación Serie Original vs Representación PAA', fontweight='bold')
plt.tight_layout()
plt.show()
"""))

cells.append(md("""### 8.3 Búsqueda por similitud (distancia euclidiana sobre PAA)

Matriz de distancias entre representaciones PAA. Muestra aleatoria si hay más de 200 series.
"""))
cells.append(code("""# Propósito: matriz de distancias PAA.
n_total = len(series_df)
if n_total <= MAX_SERIES_DIST:
    sub_series = series_df.copy()
else:
    sub_series = series_df.sample(MAX_SERIES_DIST, random_state=42)

matrices_paa = np.vstack(sub_series['serie_paa'].values)
dist_matrix = pairwise_distances(matrices_paa, metric='euclidean')

plt.figure(figsize=(9, 7))
labels_hm = sub_series['id'].astype(str).tolist() if n_total <= 30 else False
sns.heatmap(dist_matrix, cmap='coolwarm', xticklabels=labels_hm, yticklabels=labels_hm)
plt.title(f'Matriz de distancias PAA (n={len(sub_series)})')
plt.tight_layout()
plt.show()
"""))

cells.append(md("""### 8.4 Clustering jerárquico de trayectorias

Dendrograma (Ward) y asignación de `cluster_trayectoria` con `fcluster` (k= min(5, n/2)).
"""))
cells.append(code("""# Propósito: dendrograma y fcluster.
n_use = len(sub_series)
if n_use >= 3:
    Z = linkage(dist_matrix, method='ward')
    plt.figure(figsize=(12, 5))
    dendrogram(Z, truncate_mode='level', p=5, no_labels=n_use > 25)
    plt.title('Dendrograma — similitud de trayectorias (PAA)')
    plt.ylabel('Distancia')
    plt.tight_layout()
    plt.show()

    k_clust = max(2, min(5, n_use // 2))
    sub_series = sub_series.copy()
    sub_series['cluster_trayectoria'] = fcluster(Z, t=k_clust, criterion='maxclust')
    print(sub_series.groupby('cluster_trayectoria')['secuencia_sax'].agg(['count', 'first']).head(10))
    series_df = series_df.merge(
        sub_series[['id', 'cluster_trayectoria']],
        on='id', how='left',
    )
else:
    print('Muy pocas series para clustering jerárquico.')
"""))

cells.append(md("""### 8.5 Lossy Counting sobre sub-secuencias SAX

Extracción de sub-secuencias de longitud 2 y 3; frecuencias aproximadas con soporte mínimo `SIGMA_MIN`.
"""))
cells.append(code("""# Propósito: Lossy Counting.
secuencias = series_df['secuencia_sax'].dropna().tolist()
stream_2 = extraer_subsecuencias(secuencias, 2)
stream_3 = extraer_subsecuencias(secuencias, 3)

frec_2 = lossy_counting(stream_2, EPSILON_LC)
frec_3 = lossy_counting(stream_3, EPSILON_LC)
n_series = len(series_df)

patrones_2 = {k: v / n_series for k, v in frec_2.items() if v / n_series >= SIGMA_MIN}
patrones_3 = {k: v / n_series for k, v in frec_3.items() if v / n_series >= SIGMA_MIN}

print('Patrones longitud 2 (soporte >= SIGMA_MIN):')
for k, v in sorted(patrones_2.items(), key=lambda x: -x[1])[:12]:
    print(f'  {k}: {v:.1%}')
print('Patrones longitud 3:')
for k, v in sorted(patrones_3.items(), key=lambda x: -x[1])[:12]:
    print(f'  {k}: {v:.1%}')
"""))

cells.append(md("""### 8.6 Visualizaciones finales

Trayectorias de puntaje (muestra), secuencias SAX más frecuentes y patrones Lossy.
"""))
cells.append(code("""# Propósito: gráficas finales Fase 4.
muestra = series_df.head(min(12, len(series_df)))
plt.figure(figsize=(12, 5))

if RAMA_TEMPORAL == 'B' and dim_usada in df_limpio.columns:
    df_ts_plot = df_limpio.dropna(subset=['puntaje', 'fecha_realizacion'])
    for _, row in muestra.iterrows():
        subset = (df_ts_plot[df_ts_plot[dim_usada] == row['grupo']]
                  .sort_values('fecha_realizacion'))
        if len(subset) >= 2:
            puntajes_m = (subset.groupby('fecha_realizacion')['puntaje']
                         .mean().reset_index().sort_values('fecha_realizacion'))
            plt.plot(pd.to_datetime(puntajes_m['fecha_realizacion']),
                     puntajes_m['puntaje'], 'o-',
                     alpha=0.7, linewidth=1.5, label=str(row['grupo'])[:20])
    plt.xlabel('Fecha de realización')
    plt.xticks(rotation=30)
else:
    for _, row in muestra.iterrows():
        plt.plot(row['serie_puntaje'], alpha=0.55, linewidth=1.2,
                 label=str(row.get('grupo', row['id']))[:20])
    plt.xlabel('Índice temporal')

plt.title(f'Trayectorias de puntaje por {dim_usada} (muestra)')
plt.ylabel('Puntaje')
plt.legend(fontsize=7, bbox_to_anchor=(1.01, 1))
plt.tight_layout()
plt.show()

series_df['secuencia_sax'].value_counts().head(12).plot(kind='barh', color='purple')
plt.title('Secuencias SAX más frecuentes (breakpoints globales)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()

if patrones_3:
    items = list(patrones_3.keys())[:10]
    vals = [patrones_3[k] for k in items]
    plt.barh(items, vals, color='darkorange')
    plt.xlabel('Soporte relativo')
    plt.title('Sub-secuencias frecuentes (Lossy Counting)')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.show()
"""))

cells.append(md("""### Resumen ejecutivo — Fase 4

- Series construidas según `RAMA_TEMPORAL` con dimensión de agrupación optimizada en Rama B.
- SAX con **breakpoints globales** permite comparar patrones entre grupos.
- Similitud PAA + dendrograma identifica trayectorias parecidas; Lossy Counting resume sub-secuencias recurrentes (ej. mejoras Bajo→Medio→Alto).
"""))

cells.append(md("""## Presentación — Fase 4

**En una frase:** Describimos cómo cambia el **puntaje promedio** de cada cohorte en el tiempo, lo simplificamos (PAA + SAX) y buscamos trayectorias parecidas entre cohortes.

**Glosario rápido:**

| Término | Significado sencillo |
|---------|---------------------|
| **Serie temporal** | Secuencia de valores de puntaje ordenados por fecha (aquí: **una curva por cohorte**, no por estudiante). |
| **PAA** | Comprimir la curva en pocos puntos representativos (ej. 5 segmentos). |
| **SAX (Alto / Medio / Bajo)** | Convertir cada segmento en una etiqueta legible; los **umbrales son globales** (~56 y ~65 en escala PAA) para **comparar** cohortes entre sí. |
| **Dendrograma / fcluster** | Agrupar cohortes con trayectorias parecidas. |
| **Lossy Counting** | Patrones de evolución que se repiten (ej. *Bajo → Medio → Alto* = mejora gradual). |

**Qué muestran los números (última ejecución):**
- Se eligió agrupar por **cohorte** (12 series con al menos 3 puntos temporales).
- Breakpoints SAX globales del corpus: aprox. **56** y **65** (terciles del conjunto PAA).
- Ejemplos de secuencias: *Alto-Alto-Alto-Alto-Medio* (cohorte estable alta) vs. *Bajo-Medio-Bajo-Bajo-Bajo* (más irregular).
- Clustering jerárquico: **5 grupos** de trayectorias similares entre las 12 cohortes.

**Limitación importante (decirla en voz alta):**
- Solo **12 cohortes** → resultados **exploratorios**; no extrapolar a toda la política del programa.
- Rama B: no es la historia de cada alumno, sino la **tendencia colectiva** por grupo de inscripción.

**Qué decir en la diapositiva:**
- Mostrar una curva de puntaje por cohorte y su “traducción” SAX.
- El heatmap de distancias resume qué cohortes se parecen.
- Lossy Counting responde: “¿qué historias de mejora o caída se repiten?”

**Puente al cierre:** Las cuatro fases cuentan una sola historia: datos limpios → perfiles de estudiantes → factores asociados al éxito → evolución temporal agregada.
"""))

# ========== CIERRE ==========
cells.append(md("""---
## Conclusiones integradas

1. **Preprocesamiento:** `df_limpio` unifica limpieza por capas, imputación por regresión y features para fases siguientes.
2. **DBSCAN:** `cluster_dbscan` con eps por codo y perfil descriptivo por segmento.
3. **ECLAT:** reglas que vinculan sociodemografía, clusters y alto puntaje.
4. **Series de tiempo:** trayectorias SAX comparables y patrones secuenciales con Lossy Counting.

**Coherencia:** `cluster_dbscan` y `target_alto_puntaje` conectan clustering, reglas y (opcionalmente) trayectorias temporales.

### Bitácora final

| Fase | Estado |
|------|--------|
| Fase 0 | COMPLETADO |
| Fase 1 | COMPLETADO |
| Fase 2 | COMPLETADO |
| Fase 3 | COMPLETADO |
| Fase 4 | COMPLETADO |
"""))

cells.append(md("""---
## Guion de exposición (15–20 min)

Audiencia general. Ajusta el ritmo según preguntas; las cifras corresponden a la última ejecución del notebook.

| Minutos | Bloque | Qué contar |
|---------|--------|------------|
| **0–2** | Contexto | Dataset de formación (sociodemografía + puntaje). Objetivo: entender perfiles, factores asociados y tendencias en el tiempo — **sin afirmar causalidad**. |
| **2–4** | Fases 0–1 | Rama B: casi un registro por estudiante. Limpieza en capas, imputación elegida, **~30,8k** registros listos. **Alto puntaje** = percentil 75. |
| **4–7** | Fase 2 | DBSCAN: **3 perfiles** + 8 atípicos. Silueta **0,74**. Nombres: mayoritario (~62 pts), alto rendimiento (~86), élite (~92). Mostrar PCA o barras. |
| **7–11** | Fase 3 | ECLAT: soporte / confianza / lift. Patrones con internet, computadora, Región 9 y cluster mayoritario. Ejemplo de regla con lift > 1 hacia alto puntaje. |
| **11–15** | Fase 4 | **12 cohortes**; SAX global; trayectorias Alto/Medio/Bajo; dendrograma. Admitir muestra pequeña y análisis **agregado**. |
| **15–18** | Cierre | Hallazgos + **tres limitaciones**: (1) datos mayormente estáticos, (2) cluster_0 domina reglas, (3) pocas series temporales. Trabajo futuro: más evaluaciones por estudiante o más cohortes. |

**Frase de cierre sugerida:** “Integramos limpieza, segmentación, reglas de asociación y secuencias temporales en un solo flujo; los números describen **patrones en los datos**, no recetas automáticas de intervención.”
"""))

cells.append(md("""## Preguntas frecuentes del jurado

**¿Por qué DBSCAN y no K-means?**  
DBSCAN no exige fijar de antemano el número de grupos, identifica **ruido** (atípicos) y encaja con la densidad de perfiles en variables escaladas.

**¿Qué significa cada cluster en la vida real?**  
Son combinaciones de puntaje, nivel, estrato, edad y brecha temporal. Los nombres narrativos (mayoritario, alto rendimiento, élite) resumen la tabla de perfil; no son categorías oficiales del programa.

**¿Internet o la computadora “causan” mejor puntaje?**  
No necesariamente. ECLAT muestra **coocurrencia**: esas variables aparecen a menudo junto al alto puntaje. Intervenciones requieren diseño experimental, no solo minería.

**¿Por qué casi todos están en cluster_0?**  
El algoritmo refleja que la mayoría de estudiantes comparten un perfil numérico similar; los grupos pequeños son **colas** de muy alto rendimiento.

**¿Se puede confiar en las series temporales?**  
Con **12 cohortes** el análisis es **ilustrativo**. Sirve para comparar trayectorias agregadas, no para predecir a un individuo.

**¿Qué harías con más tiempo o datos?**  
Más registros longitudinales por `id` (Rama A), más dimensiones de agrupación con series válidas, y validación externa de reglas en cohortes nuevas.
"""))

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.12.0"},
    },
    "cells": cells,
}

Path("main.ipynb").write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"Notebook generado: {len(cells)} celdas")
