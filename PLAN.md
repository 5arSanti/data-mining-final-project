# 🔧 PROMPT DE MEJORA — PROYECTO FINAL MINERÍA DE DATOS
## Análisis de estado actual y especificación de correcciones

---

## ESTADO GENERAL DEL NOTEBOOK

El pipeline está estructuralmente completo y ejecutable. Las cuatro fases están conectadas, la bitácora es coherente, las funciones utilitarias están bien modularizadas y la narrativa de presentación es clara y útil.

Sin embargo, el análisis revela **problemas técnicos concretos** (uno es un bug silencioso de métricas), **análisis que sistemáticamente producen vacío** (reglas de ruido, vacío por diseño), y **visualizaciones y conexiones inter-fases faltantes** que afectan directamente la calidad analítica del entregable.

El objetivo de este prompt es **reparar, enriquecer y elevar el notebook existente** sin reestructurarlo. Todo el código que no se mencione explícitamente debe preservarse tal como está.

---

## 🔴 PROBLEMAS CRÍTICOS (CORREGIR OBLIGATORIAMENTE)

---

### CRÍTICO 1 — Bug silencioso: dos objetos DBSCAN con posible inconsistencia de métricas

**Ubicación:** Fase 2, sección 6.3

**El problema:**  
El notebook entrena DOS instancias DBSCAN separadas: una dentro de `seleccionar_eps_dbscan` (que produce los `labels` finales) y otra externa llamada `dbscan` que se usa exclusivamente para calcular `dbscan.core_sample_indices_`. Aunque en este caso producen el mismo resultado porque ambas usan `eps_final`, es un patrón frágil: si `eps_final` difiere por redondeo u orden de operación, los `n_core` / `n_border` reportados NO corresponderán a los clusters asignados en `df_limpio`.

**Corrección:**  
Eliminar el objeto `dbscan` externo. Extraer `core_sample_indices_` directamente del objeto construido dentro de `seleccionar_eps_dbscan`, retornándolo como parte del diccionario resultado.

```python
# En la función seleccionar_eps_dbscan, modificar el diccionario 'mejor' para incluir:
mejor = {
    'eps': eps,
    'labels': labels,
    'davies': davies,
    'n_clusters': n_cl,
    'dbscan_obj': DBSCAN(eps=eps, min_samples=min_samples).fit(X_scaled)  # retener objeto
}

# En la sección 6.3, reemplazar:
# dbscan = DBSCAN(eps=eps_final, min_samples=min_samples_elegido)
# dbscan.fit(X_scaled)
# Por:
dbscan_obj = resultado_db['dbscan_obj']
n_core = len(dbscan_obj.core_sample_indices_)
```

---

### CRÍTICO 2 — Análisis de reglas de ruido vacío por diseño matemático

**Ubicación:** Fase 3, sección 7.4

**El problema:**  
`cluster_dbscan=ruido` tiene **8 registros** sobre ~30,800. Su soporte máximo posible es `8/30800 ≈ 0.00026`, que está **555 veces por debajo** del `MIN_SUPPORT = 0.15`. La celda que muestra `reglas_ruido` **siempre estará vacía**, y esto nunca se comunica en el notebook. El análisis parece incompleto cuando en realidad es imposible por diseño.

**Corrección en dos partes:**

**Parte A — Comunicar explícitamente la imposibilidad:**
```python
# Después de calcular reglas_ruido, añadir:
soporte_maximo_ruido = (df_limpio['cluster_dbscan'] == 'ruido').sum() / len(df_limpio)
print(f"\n⚠️  Nota metodológica:")
print(f"   cluster_dbscan=ruido tiene {(df_limpio['cluster_dbscan'] == 'ruido').sum()} registros")
print(f"   Soporte máximo posible: {soporte_maximo_ruido:.5f}")
print(f"   MIN_SUPPORT = {MIN_SUPPORT} → Las reglas de ruido son matemáticamente imposibles.")
print(f"   Esto es coherente: el ruido DBSCAN es, por definición, infrecuente.")
```

**Parte B — Redirigir el análisis de atípicos:**  
Reemplazar el análisis vacío por una **descripción exploratoria** de los 8 registros atípicos:
```python
# Perfil descriptivo de los registros de ruido
ruido_df = df_limpio[df_limpio['cluster_dbscan'] == 'ruido']
print("Perfil de registros atípicos (ruido DBSCAN):")
cols_perfil = ['puntaje', 'nivel', 'estrato', 'edad', 'target_alto_puntaje']
cols_perfil = [c for c in cols_perfil if c in ruido_df.columns]
display(ruido_df[cols_perfil].describe().round(2))
display(ruido_df[['id'] + cols_perfil].head(8))
```

---

### CRÍTICO 3 — Networkx ausente (requerimiento incumplido)

**Ubicación:** Fase 3, sección 7.5

**El problema:**  
El system prompt original y los lineamientos del proyecto especifican explícitamente la construcción de un **grafo de red con `networkx`** para mapear antecedentes y consecuentes. El notebook reemplaza esto por un heatmap. La librería `networkx` está importada en la celda inicial pero no se usa.

**Corrección — Añadir celda después del heatmap:**
```python
# Propósito: red de afinidad entre antecedentes y consecuentes (top 25 reglas por affinity).
if not rules_df.empty:
    top_net = rules_df.head(min(25, len(rules_df)))
    graph = nx.DiGraph()

    for _, row in top_net.iterrows():
        ant = row['antecedent'][:25]  # truncar para legibilidad
        con = row['consequent'][:20]
        lift = row['lift']
        graph.add_edge(ant, con, weight=lift)

    plt.figure(figsize=(16, 10))
    pos = nx.spring_layout(graph, seed=42, k=2.5)
    
    # Diferenciar nodos antecedente vs consecuente por color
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
```

---

## 🟠 PROBLEMAS ANALÍTICOS (CORREGIR PARA COMPLETITUD)

---

### ANALÍTICO 1 — EDA inicial ausente en Fase 1

**Problema:**  
La Fase 1 pasa directamente de `df.info()` a la limpieza de duplicados sin ninguna exploración visual. Los talleres de referencia incluyen análisis exploratorio previo a la limpieza. Solo hay un histograma de `puntaje` al final como criterio de salida, y es insuficiente.

**Añadir celda inmediatamente después de la sección 1.2 (inspección inicial):**

```python
# Propósito: análisis exploratorio visual antes de la limpieza.

# 1. Distribuciones de variables numéricas clave
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ['puntaje', 'nivel', 'estrato']):
    if col in df.columns:
        df[col].hist(bins=25, ax=ax, color='steelblue', edgecolor='white')
        ax.set_title(f'Distribución: {col}')
        ax.set_xlabel(col)
plt.suptitle('Distribución de variables numéricas (datos crudos)', fontweight='bold')
plt.tight_layout()
plt.show()

# 2. Distribución de variables categóricas clave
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

# 3. Mapa de correlación entre variables numéricas
cols_corr = [c for c in ['puntaje', 'nivel', 'estrato'] if c in df.columns]
if len(cols_corr) >= 2:
    df_num_corr = df[cols_corr].apply(pd.to_numeric, errors='coerce')
    plt.figure(figsize=(6, 4))
    sns.heatmap(df_num_corr.corr(), annot=True, fmt='.2f',
                cmap='coolwarm', vmin=-1, vmax=1, linewidths=0.5)
    plt.title('Correlación entre variables numéricas (datos crudos)')
    plt.tight_layout()
    plt.show()
```

---

### ANALÍTICO 2 — Variable `brecha_registro_realizacion` sin validación de viabilidad

**Problema:**  
La variable `brecha_registro_realizacion` se calcula en la sección 1.7 como diferencia en días entre `fecha_realizacion` y `fecha_de_registro`. Si una de estas columnas tiene muchos nulos o valores inconsistentes (reportados en `reporte_validacion`), la variable puede tener >50% de NaN silenciosamente. En Fase 2 se usa como feature de clustering sin verificar su calidad.

**Añadir validación inmediatamente después de crear la variable:**
```python
# Validación de viabilidad de brecha_registro_realizacion
if 'brecha_registro_realizacion' in df_limpio.columns:
    n_nulos_brecha = df_limpio['brecha_registro_realizacion'].isnull().sum()
    pct_nulos_brecha = n_nulos_brecha / len(df_limpio) * 100
    negativos_brecha = (df_limpio['brecha_registro_realizacion'] < 0).sum()
    
    print(f"brecha_registro_realizacion:")
    print(f"  Nulos: {n_nulos_brecha} ({pct_nulos_brecha:.1f}%)")
    print(f"  Negativos (inconsistencia temporal): {negativos_brecha}")
    print(f"  Media: {df_limpio['brecha_registro_realizacion'].mean():.1f} días")
    
    if pct_nulos_brecha > 50:
        print("  ⚠️  Más del 50% de nulos — se excluirá del clustering automáticamente")
        # La función preparar_features_clustering ya maneja esto correctamente
```

---

### ANALÍTICO 3 — Ausencia de visualización comparativa por estrategia de imputación

**Problema:**  
La función `comparar_estadisticas` existe y se llama, pero solo compara media, mediana y desviación estándar en tres columnas. No hay visualización de **la distribución completa** antes y después de la imputación por regresión, que es la estrategia metodológicamente más justificada y la que se adopta como `df_limpio`. Sin esta comparativa visual el análisis de imputación queda incompleto.

**Añadir después de la comparativa de estadísticas (sección 1.5.5):**
```python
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
```

---

### ANALÍTICO 4 — Gráfico K-distancia sin comparativa de eps candidatos

**Problema:**  
El gráfico K-distancia muestra el eps del codo pero la función `seleccionar_eps_dbscan` prueba una rejilla de 8 candidatos y elige por Davies-Bouldin. El eps final puede diferir del codo visualmente marcado, sin que el notebook explique la diferencia. El usuario no puede ver qué eps se probaron ni cuál ganó.

**Añadir después de la celda de entrenamiento DBSCAN (sección 6.3):**
```python
# Propósito: mostrar resultados de la búsqueda en rejilla de eps.
if eps_final != eps_codo:
    print(f"\n📌 Ajuste de eps:")
    print(f"   eps del codo visual:  {eps_codo:.4f}")
    print(f"   eps seleccionado:     {eps_final:.4f} (menor Davies-Bouldin)")
    print(f"   Davies-Bouldin final: {resultado_db['davies']:.4f}")
    print(f"   Clusters resultantes: {resultado_db['n_clusters']}")
else:
    print(f"\n📌 eps del codo ({eps_codo:.4f}) fue confirmado como óptimo.")
    
# Tabla de candidatos probados (reconstruir para documentación)
eps_base = eps_codo
candidatos_log = []
for factor in [0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0]:
    eps_c = eps_base * factor
    lab_c = DBSCAN(eps=eps_c, min_samples=min_samples_elegido).fit_predict(X_scaled)
    n_c = len(set(lab_c[lab_c != -1]))
    pct_r = (lab_c == -1).mean() * 100
    candidatos_log.append({'eps_factor': f'×{factor}', 'eps': round(eps_c, 4),
                           'n_clusters': n_c, 'pct_ruido': round(pct_r, 1)})
    
display(pd.DataFrame(candidatos_log))
```

---

### ANALÍTICO 5 — Fase 4 sin visualización PAA vs serie original

**Problema:**  
La reducción PAA es el paso técnico más importante de la Fase 4 (toda la comparabilidad SAX depende de ella) pero no tiene ninguna visualización que muestre **cómo comprime la serie original**. El lector no puede evaluar si `N_SEGMENTS=5` es una buena elección.

**Añadir después de calcular `serie_paa` (sección 8.2):**
```python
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
    ax.set_title(f"Grupo: {row['grupo']}\nSAX: {row['secuencia_sax']}", fontsize=9)
    ax.legend(fontsize=8)
    ax.set_xlabel('Tiempo normalizado')
    ax.set_ylabel('Puntaje')

plt.suptitle('Comparación Serie Original vs Representación PAA', fontweight='bold')
plt.tight_layout()
plt.show()
```

---

## 🟡 MEJORAS DE ANÁLISIS (ENRIQUECER EL NOTEBOOK)

---

### MEJORA 1 — Conexión explícita entre Fase 2 y Fase 3 (puente inter-fases faltante)

**Contexto:**  
`cluster_dbscan` entra como ítem en ECLAT pero su interpretación queda implícita. El lector no puede responder fácilmente: "¿qué features sociodemográficas distinguen a `cluster_2` (alto rendimiento) de `cluster_0`?". Esto debería mostrarse antes de que ECLAT lo use como variable.

**Añadir celda al final de Fase 2 (antes del separador de Fase 3):**
```python
# Propósito: perfil sociodemográfico por cluster para contextualizar ítems ECLAT.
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
        pivot_norm = pivot.div(pivot.sum(axis=0), axis=1)  # proporción por cluster
        pivot_norm.plot(kind='bar', ax=ax, colormap='Set2', edgecolor='white', legend=False)
        ax.set_title(f'Distribución de {col} por cluster')
        ax.tick_params(axis='x', rotation=30)
        ax.set_ylabel('Proporción')
    
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper right', title='Cluster', fontsize=9)
    plt.suptitle('Perfil sociodemográfico por cluster DBSCAN', fontweight='bold')
    plt.tight_layout()
    plt.show()
```

---

### MEJORA 2 — Visualización de evolución temporal antes de construir series

**Contexto:**  
La Fase 4 construye series por cohorte, pero nunca se muestra visualmente cuántas fechas de realización distintas hay, cuál es su distribución temporal, ni cómo varían los puntajes en el tiempo a nivel global. Esto contextualizaría las 12 cohortes.

**Añadir al inicio de Fase 4, antes de construir `series_df`:**
```python
# Propósito: exploración temporal previa a construcción de series.
if 'fecha_realizacion' in df_limpio.columns:
    df_temp = df_limpio.dropna(subset=['fecha_realizacion', 'puntaje'])
    
    # Distribución de fechas de realización
    plt.figure(figsize=(12, 4))
    df_temp['fecha_realizacion'].dt.to_period('M').value_counts().sort_index().plot(
        kind='bar', color='purple', alpha=0.8, edgecolor='white')
    plt.title('Distribución de registros por mes de realización')
    plt.xlabel('Mes')
    plt.ylabel('N° de registros')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    
    # Evolución del puntaje promedio mensual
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
```

---

### MEJORA 3 — Interpretación narrativa automática de las top 5 reglas

**Contexto:**  
La presentación dice "top 5 reglas más relevantes interpretadas en lenguaje de negocio" pero esto está escrito a mano en la sección de presentación. Debería generarse **dinámicamente** desde `rules_df` para que el análisis sea reproducible con cualquier dataset.

**Reemplazar la sección de interpretación estática en Fase 3:**
```python
# Propósito: interpretación dinámica de las top 5 reglas por lift.
if not rules_df.empty:
    print("\n📋 TOP 5 REGLAS MÁS RELEVANTES (ordenadas por Lift):")
    print("=" * 70)
    for i, (_, r) in enumerate(rules_df.head(5).iterrows(), 1):
        print(f"\n  Regla {i}:")
        print(f"  SI aparece:  {r['antecedent']}")
        print(f"  ENTONCES:    {r['consequent']}")
        print(f"  ├─ Soporte:   {r['support']:.1%} (presente en {r['support']*100:.1f}% de registros)")
        print(f"  ├─ Confianza: {r['confidence']:.1%} (probabilidad condicional)")
        print(f"  └─ Lift:      {r['lift']:.2f}x más probable que al azar")
        
        # Interpretación automática del lift
        if r['lift'] > 2:
            nivel = "asociación muy fuerte"
        elif r['lift'] > 1.5:
            nivel = "asociación notable"
        else:
            nivel = "asociación moderada"
        print(f"     → {nivel.upper()}")
    print("=" * 70)
    print("\n⚠️  Recordatorio: estas reglas describen coocurrencia, no causalidad.")
```

---

### MEJORA 4 — Trayectorias con eje de fecha real (no índice entero)

**Problema:**  
El gráfico de trayectorias en la sección 8.6 usa índice entero como eje X. En Rama B (cohortes), las fechas reales son más interpretables y permiten comparar cuándo cada cohorte alcanza su pico.

**Reemplazar el gráfico de trayectorias en sección 8.6:**
```python
# Propósito: trayectorias con fechas reales (Rama B) o índice normalizado (Rama A).
muestra = series_df.head(min(12, len(series_df)))
plt.figure(figsize=(12, 5))

if RAMA_TEMPORAL == 'B' and dim_usada in df_limpio.columns:
    df_ts_plot = df_limpio.dropna(subset=['puntaje', 'fecha_realizacion'])
    for _, row in muestra.iterrows():
        subset = (df_ts_plot[df_ts_plot[dim_usada] == row['grupo']]
                  .sort_values('fecha_realizacion'))
        if len(subset) >= 2:
            fechas = pd.to_datetime(subset['fecha_realizacion'])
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
```

---

## 🟢 AJUSTES MENORES DE PRESENTACIÓN

---

### AJUSTE 1 — Tabla resumen de nulos imputados por regresión logística

Añadir después de `df_regresion` las columnas binarias efectivamente imputadas y cuántos valores se rellenaron:

```python
# Propósito: reporte de imputación por regresión logística.
print("Columnas imputadas por regresión logística:")
for col in columnas_binarias_objetivo:
    if col in df_regresion.columns:
        n_imputados = df_cleaned[col].isnull().sum()
        n_final = df_regresion[col].isnull().sum()
        if n_imputados > 0:
            print(f"  {col}: {n_imputados} nulos → {n_final} restantes ({n_imputados - n_final} imputados)")
```

---

### AJUSTE 2 — Verificación explícita de cero nulos antes de cerrar Fase 1

El criterio de salida de Fase 1 debería ser un assert o print claro:

```python
# Propósito: verificación final de criterio de salida Fase 1.
nulos_finales = df_limpio.isnull().sum()
cols_con_nulos = nulos_finales[nulos_finales > 0]

if cols_con_nulos.empty:
    print("✅ CRITERIO DE SALIDA FASE 1 CUMPLIDO: df_limpio sin valores faltantes.")
else:
    print("⚠️  Columnas con nulos residuales (no bloquean el pipeline):")
    display(cols_con_nulos.to_frame('nulos_residuales'))
    print("   Estas columnas serán excluidas automáticamente en clustering y ECLAT.")
```

---

### AJUSTE 3 — Silueta negativa sin contexto en presentación de Fase 2

**Contexto:**  
La tabla de presentación de Fase 2 menciona silueta ~0.74 como un resultado bueno. Sin embargo, el código incluye `if sil < 0: print('Nota: silueta negativa...')`. Si en otra ejecución la silueta es baja o negativa, la presentación quedaría desactualizada.

**Reemplazar la tabla fija de presentación** por una celda que genere la tabla dinámicamente desde `perfil_clusters`:

```python
# Propósito: tabla de presentación dinámica de clusters.
if 'perfil_clusters' in dir() and not perfil_clusters.empty:
    tabla_pres = perfil_clusters.copy()
    tabla_pres['nombre_perfil'] = tabla_pres.index.map(
        lambda c: NOMBRES_PERFIL.get(c, f'Cluster {c}'))
    
    # Añadir descripción automática basada en puntaje
    def describir_cluster(row):
        p = row.get('puntaje_medio', 0)
        if p >= 85: return 'Élite académica'
        elif p >= 70: return 'Alto rendimiento'
        elif p >= 50: return 'Perfil base'
        else: return 'Bajo rendimiento'
    
    tabla_pres['descripcion'] = tabla_pres.apply(describir_cluster, axis=1)
    display(tabla_pres)
    
    if 'sil' in dir():
        print(f"\nCoeficiente de Silueta global: {sil:.4f}")
        calidad = "excelente" if sil > 0.7 else "buena" if sil > 0.5 else "moderada"
        print(f"Interpretación: separación {calidad} entre clusters.")
```

---

## ORDEN DE IMPLEMENTACIÓN RECOMENDADO

| Prioridad | ID | Descripción | Impacto |
|---|---|---|---|
| 🔴 1 | CRÍTICO 1 | Bug DBSCAN — dos objetos inconsistentes | Corrección técnica |
| 🔴 2 | CRÍTICO 2 | Análisis de ruido vacío — documentar y redirigir | Coherencia analítica |
| 🔴 3 | CRÍTICO 3 | Red networkx faltante | Requerimiento incumplido |
| 🟠 4 | ANALÍTICO 1 | EDA visual en Fase 1 | Completitud de análisis |
| 🟠 5 | ANALÍTICO 4 | Rejilla de eps documentada | Transparencia metodológica |
| 🟠 6 | ANALÍTICO 5 | PAA vs original visualizado | Validación de compresión |
| 🟡 7 | MEJORA 1 | Perfil sociodemográfico por cluster | Conexión Fase 2 → Fase 3 |
| 🟡 8 | MEJORA 2 | Evolución temporal global | Contextualización Fase 4 |
| 🟡 9 | MEJORA 3 | Interpretación dinámica de reglas | Reproducibilidad |
| 🟡 10 | MEJORA 4 | Trayectorias con fechas reales | Legibilidad |
| 🟢 11 | AJUSTE 1 | Reporte imputación regresión | Documentación |
| 🟢 12 | AJUSTE 2 | Verificación nulos Fase 1 | Criterio de salida |
| 🟢 13 | AJUSTE 3 | Tabla clusters dinámica | Robustez presentación |

---

## DIRECTRICES PARA EL AGENTE AL IMPLEMENTAR

1. **No reescribir** celdas que no están mencionadas en este prompt. Solo insertar las celdas nuevas o modificar las líneas específicas indicadas.
2. **Preservar todos los nombres de variables** existentes (`df_limpio`, `rules_df`, `series_df`, etc.).
3. **Mantener el estilo visual** global: `sns.set_theme`, `plt.rcParams`, paletas `viridis`/`YlOrRd`/`coolwarm` según el tipo de gráfico.
4. **Cada celda nueva** debe iniciar con `# Propósito: ...` como patrón del notebook.
5. **Todo texto visible** (títulos, labels, prints) en español.
6. **Al implementar CRÍTICO 1**, verificar que `n_core`, `n_border` en las métricas usen el objeto DBSCAN corregido.
7. **Al implementar MEJORA 4**, respetar la bifurcación `RAMA_TEMPORAL` para no romper el caso Rama A.

---

*Prompt de mejora generado a partir del análisis del notebook main.ipynb*  
*Versión: 1.0 | Basado en: system prompt MINERÍA DE DATOS v1.0*