# 🔧 PROMPT DE MEJORA FOCALIZADO — FASE 4 Y CLARIDAD NARRATIVA
## Trayectorias · SAX · Lossy Counting · Coherencia expositiva para audiencia general

---

## CONTEXTO DEL ANÁLISIS

Este prompt parte del notebook actual en su estado **post-mejoras**. El pipeline técnico es correcto y ejecutable. Los problemas que se abordan aquí son de dos naturalezas distintas pero relacionadas:

1. **Fase 4 — Visualizaciones específicas:** Las tres gráficas principales (trayectorias por cohorte, distribución SAX, Lossy Counting) son técnicamente funcionales pero visualmente opacas. Generan salidas que no comunican lo que los datos realmente muestran.

2. **Notebook completo — Claridad narrativa:** Cada fase tiene secciones de "Presentación" al final que son buenas, pero el cuerpo técnico del notebook (lo que el audiencia ve durante la ejecución) carece de framing narrativo por cada visualización individual. Una persona sin formación técnica que vea el notebook ejecutándose no entendería qué significan los outputs intermedios.

Ambos puntos se resuelven con las instrucciones a continuación. **No modificar ningún código que no se mencione explícitamente.**

---

## PARTE A — FASE 4: CORRECCIÓN DE VISUALIZACIONES

---

### A1 — PROBLEMA: Gráfico de trayectorias por cohorte (sección 8.6)

**Por qué no funciona:**
- Con 12 cohortes en el mismo eje y líneas `o-` superpuestas, se forma un "espagueti" ilegible.
- La leyenda fuera del gráfico (`bbox_to_anchor=(1.01,1)`) frecuentemente se recorta al exportar.
- Las líneas no distinguen qué cohortes son "similares" (el clustering jerárquico de 8.4 ya lo calculó pero no se usa aquí).
- No hay referencia al promedio global que permita comparar si una cohorte está por encima o por debajo.
- Las etiquetas del eje X con `pd.to_datetime` en fechas reales pueden solaparse o mostrar timestamps completos.

**Solución — Reemplazar el bloque de trayectorias en la sección 8.6 con el siguiente código:**

```python
# Propósito: trayectorias por cohorte coloreadas por cluster de trayectoria,
# con banda de promedio global como referencia de comparación.

if RAMA_TEMPORAL == 'B' and dim_usada in df_limpio.columns:
    df_ts_plot = df_limpio.dropna(subset=['puntaje', 'fecha_realizacion']).copy()

    # Calcular promedio global por fecha como referencia
    promedio_global = (df_ts_plot
                       .groupby('fecha_realizacion')['puntaje']
                       .mean()
                       .reset_index()
                       .sort_values('fecha_realizacion'))

    # Paleta por cluster de trayectoria (si existe) o por cohorte
    usa_cluster = 'cluster_trayectoria' in series_df.columns
    paleta = plt.cm.get_cmap('tab10', max(series_df['cluster_trayectoria'].nunique()
                                          if usa_cluster else len(series_df), 2))

    fig, ax = plt.subplots(figsize=(14, 6))

    # Línea de referencia global
    ax.plot(pd.to_datetime(promedio_global['fecha_realizacion']),
            promedio_global['puntaje'],
            color='black', linewidth=2.5, linestyle='--',
            zorder=5, label='Promedio global')

    for i, (_, row) in enumerate(series_df.iterrows()):
        subset = (df_ts_plot[df_ts_plot[dim_usada] == row['grupo']]
                  .sort_values('fecha_realizacion'))
        if len(subset) < 2:
            continue

        puntajes_m = (subset.groupby('fecha_realizacion')['puntaje']
                     .mean().reset_index().sort_values('fecha_realizacion'))
        fechas = pd.to_datetime(puntajes_m['fecha_realizacion'])
        vals = puntajes_m['puntaje'].values

        color_idx = (int(row['cluster_trayectoria']) - 1
                     if usa_cluster and pd.notna(row.get('cluster_trayectoria')) else i)
        color = paleta(color_idx % 10)

        label_cl = (f"Grupo {int(row['cluster_trayectoria'])}"
                    if usa_cluster and pd.notna(row.get('cluster_trayectoria')) else None)

        ax.plot(fechas, vals, 'o-', color=color, linewidth=1.6,
                alpha=0.75, markersize=5)

        # Anotar la cohorte y su secuencia SAX al final de la línea
        sax_label = str(row.get('secuencia_sax', ''))
        nombre_grupo = str(row['grupo'])[:18]
        ax.annotate(f"{nombre_grupo}\n({sax_label})",
                    xy=(fechas.iloc[-1], vals[-1]),
                    xytext=(5, 0), textcoords='offset points',
                    fontsize=6.5, va='center', color=color)

    # Leyenda de clusters de trayectoria
    if usa_cluster:
        handles_cl = []
        for cl in sorted(series_df['cluster_trayectoria'].dropna().unique()):
            c = paleta((int(cl) - 1) % 10)
            handles_cl.append(plt.Line2D([0], [0], color=c, linewidth=2,
                                          label=f'Trayectoria tipo {int(cl)}'))
        handles_cl.append(plt.Line2D([0], [0], color='black', linewidth=2.5,
                                      linestyle='--', label='Promedio global'))
        ax.legend(handles=handles_cl, loc='upper left', fontsize=8, framealpha=0.9)

    ax.set_title(f'Evolución del puntaje promedio por {dim_usada}\n'
                 f'(cada línea = una {dim_usada}; colores = grupos de trayectoria similar)',
                 fontsize=12, fontweight='bold')
    ax.set_xlabel('Fecha de realización')
    ax.set_ylabel('Puntaje promedio')
    ax.xaxis.set_tick_params(rotation=30)

    # Formatear fechas en eje X de forma legible
    import matplotlib.dates as mdates
    ax.xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(maxticks=8))

    fig.tight_layout()
    plt.show()

else:
    # Rama A: índice temporal normalizado
    fig, ax = plt.subplots(figsize=(12, 5))
    for _, row in series_df.head(min(12, len(series_df))).iterrows():
        ax.plot(row['serie_puntaje'], alpha=0.55, linewidth=1.2,
                label=str(row.get('grupo', row['id']))[:20])
    ax.set_xlabel('Índice temporal')
    ax.set_ylabel('Puntaje')
    ax.set_title('Trayectorias de puntaje (muestra)', fontweight='bold')
    ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1))
    plt.tight_layout()
    plt.show()
```

---

### A2 — PROBLEMA: Gráfico de secuencias SAX (sección 8.6)

**Por qué no funciona:**
- `series_df['secuencia_sax'].value_counts().head(12).plot(kind='barh')` muestra strings crudos como "Alto-Alto-Alto-Alto-Medio" en el eje Y. Una persona no técnica no puede interpretar este gráfico.
- No hay color semántico: "Bajo" debería ser visualmente distinto de "Alto".
- No muestra a qué cohortes corresponde cada patrón SAX.
- No conecta la secuencia con una narrativa de evolución (¿mejora? ¿deterioro? ¿estable?).

**Solución — Reemplazar el bloque SAX con dos visualizaciones complementarias:**

```python
# Propósito: dos visualizaciones SAX complementarias.
# (1) Mapa de calor: cohorte × segmento temporal, coloreado por nivel (Bajo/Medio/Alto).
# (2) Barra de frecuencia con color semántico y etiqueta narrativa.

COLORES_SAX = {'Bajo': '#E74C3C', 'Medio': '#F1C40F', 'Alto': '#27AE60'}
NIVELES_SAX = {'Bajo': 0, 'Medio': 1, 'Alto': 2}

# --- Visualización 1: Heatmap cohorte × segmento temporal ---
sax_matrix_rows = []
for _, row in series_df.iterrows():
    estados = str(row['secuencia_sax']).split('-')
    if len(estados) == N_SEGMENTS:
        sax_matrix_rows.append({
            'grupo': str(row['grupo'])[:20],
            **{f'Seg {i+1}': NIVELES_SAX.get(e, -1) for i, e in enumerate(estados)}
        })

if sax_matrix_rows:
    df_sax_heat = pd.DataFrame(sax_matrix_rows).set_index('grupo')
    seg_cols = [c for c in df_sax_heat.columns if c.startswith('Seg')]

    fig, ax = plt.subplots(figsize=(max(8, N_SEGMENTS * 1.4), max(4, len(df_sax_heat) * 0.45)))
    cmap_sax = plt.cm.colors.ListedColormap(['#E74C3C', '#F1C40F', '#27AE60'])

    im = ax.imshow(df_sax_heat[seg_cols].values, cmap=cmap_sax,
                   vmin=0, vmax=2, aspect='auto')

    ax.set_xticks(range(len(seg_cols)))
    ax.set_xticklabels([f'Segmento {i+1}\n(período {i+1}/{N_SEGMENTS})'
                        for i in range(len(seg_cols))], fontsize=9)
    ax.set_yticks(range(len(df_sax_heat)))
    ax.set_yticklabels(df_sax_heat.index.tolist(), fontsize=9)

    # Anotar el estado en cada celda
    for i in range(len(df_sax_heat)):
        for j in range(len(seg_cols)):
            val = df_sax_heat[seg_cols].iloc[i, j]
            etiqueta = {0: 'Bajo', 1: 'Medio', 2: 'Alto'}.get(val, '?')
            color_texto = 'white' if val != 1 else 'black'
            ax.text(j, i, etiqueta, ha='center', va='center',
                    fontsize=8.5, fontweight='bold', color=color_texto)

    from matplotlib.patches import Patch
    legend_elems = [Patch(facecolor=c, label=n)
                    for n, c in COLORES_SAX.items()]
    ax.legend(handles=legend_elems, loc='upper right',
              bbox_to_anchor=(1.18, 1), title='Nivel de puntaje', fontsize=9)

    ax.set_title('Trayectoria SAX por cohorte — nivel de puntaje en cada período',
                 fontsize=12, fontweight='bold', pad=12)
    ax.set_xlabel('Segmento de tiempo (PAA)', fontsize=10)
    ax.set_ylabel(dim_usada.capitalize(), fontsize=10)
    plt.tight_layout()
    plt.show()

# --- Visualización 2: Frecuencia de patrones con etiqueta narrativa ---
def interpretar_sax(secuencia_str):
    """Genera etiqueta narrativa automática para una secuencia SAX."""
    partes = secuencia_str.split('-')
    mapa = {'Bajo': 0, 'Medio': 1, 'Alto': 2}
    vals = [mapa.get(p, 1) for p in partes]
    if not vals:
        return 'Sin datos'
    tendencia = vals[-1] - vals[0]
    varianza = max(vals) - min(vals)
    if varianza == 0:
        if vals[0] == 2: return '🟢 Estable alta'
        if vals[0] == 1: return '🟡 Estable media'
        return '🔴 Estable baja'
    if tendencia > 0:
        return '📈 Mejora progresiva'
    if tendencia < 0:
        return '📉 Deterioro progresivo'
    return '〰️ Fluctuante'

vc_sax = series_df['secuencia_sax'].value_counts().head(12)
if not vc_sax.empty:
    etiquetas = [f"{seq}\n({interpretar_sax(seq)})" for seq in vc_sax.index]
    colores_barras = []
    for seq in vc_sax.index:
        tend = interpretar_sax(seq)
        if 'Mejora' in tend: colores_barras.append('#27AE60')
        elif 'Deterioro' in tend: colores_barras.append('#E74C3C')
        elif 'alta' in tend: colores_barras.append('#2ECC71')
        elif 'baja' in tend: colores_barras.append('#E67E22')
        else: colores_barras.append('#95A5A6')

    fig, ax = plt.subplots(figsize=(10, max(4, len(vc_sax) * 0.6)))
    bars = ax.barh(etiquetas[::-1], vc_sax.values[::-1],
                   color=colores_barras[::-1], edgecolor='white', height=0.65)

    for bar, val in zip(bars, vc_sax.values[::-1]):
        ax.text(bar.get_width() + 0.05, bar.get_y() + bar.get_height() / 2,
                f'{val} cohorte{"s" if val > 1 else ""}',
                va='center', fontsize=9)

    ax.set_xlabel('Número de cohortes con este patrón', fontsize=10)
    ax.set_title('Patrones de evolución académica más frecuentes (SAX)\n'
                 'Cada barra = un patrón de trayectoria; color = tipo de evolución',
                 fontsize=11, fontweight='bold')
    ax.set_xlim(0, vc_sax.max() + 2)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.show()
```

---

### A3 — PROBLEMA: Visualización de Lossy Counting (secciones 8.5 y 8.6)

**Por qué no funciona:**
- Los resultados se imprimen con `print` en texto plano. No hay tabla, no hay color, no hay orden visual.
- La barra `plt.barh(items, vals, color='darkorange')` no tiene etiquetas de soporte, ni diferencia semántica entre sub-secuencias de mejora vs. deterioro.
- No se conecta la sub-secuencia encontrada con las cohortes que la exhiben.
- No se explica qué significa un soporte de, por ejemplo, "83.3%" en el contexto de 12 cohortes.

**Solución — Reemplazar el bloque de Lossy Counting en 8.5 y su visualización en 8.6:**

**Sección 8.5 — reemplazar el bloque de prints por tabla enriquecida:**

```python
# Propósito: Lossy Counting sobre sub-secuencias SAX con tabla interpretada.
secuencias = series_df['secuencia_sax'].dropna().tolist()
stream_2 = extraer_subsecuencias(secuencias, 2)
stream_3 = extraer_subsecuencias(secuencias, 3)

frec_2 = lossy_counting(stream_2, EPSILON_LC)
frec_3 = lossy_counting(stream_3, EPSILON_LC)
n_series = len(series_df)

patrones_2 = {k: v / n_series for k, v in frec_2.items() if v / n_series >= SIGMA_MIN}
patrones_3 = {k: v / n_series for k, v in frec_3.items() if v / n_series >= SIGMA_MIN}

def tabla_patrones(patrones_dict, n_total, longitud):
    """Construye DataFrame interpretado de sub-secuencias frecuentes."""
    if not patrones_dict:
        return pd.DataFrame(columns=['sub_secuencia', 'soporte_%', 'cohortes_aprox', 'interpretacion'])

    def interpretar_subsec(s):
        partes = s.split('-')
        mapa = {'Bajo': 0, 'Medio': 1, 'Alto': 2}
        vals = [mapa.get(p, 1) for p in partes]
        if len(vals) < 2:
            return 'Sin tendencia'
        if vals[-1] > vals[0]: return '↑ Mejora'
        if vals[-1] < vals[0]: return '↓ Deterioro'
        if max(vals) - min(vals) == 0: return '→ Estable'
        return '↕ Fluctúa'

    filas = []
    for k, v in sorted(patrones_dict.items(), key=lambda x: -x[1]):
        filas.append({
            'Sub-secuencia': k,
            'Soporte (%)': f"{v:.1%}",
            f'Cohortes (~/{n_total})': f"~{round(v * n_total)}",
            'Tendencia': interpretar_subsec(k)
        })
    return pd.DataFrame(filas)

print(f"\n{'='*60}")
print(f"LOSSY COUNTING — Sub-secuencias de longitud 2")
print(f"(parámetros: ε={EPSILON_LC}, σ_min={SIGMA_MIN}, corpus={n_series} series)")
print(f"{'='*60}")
df_pat2 = tabla_patrones(patrones_2, n_series, 2)
if not df_pat2.empty:
    display(df_pat2)
else:
    print("No se encontraron sub-secuencias de longitud 2 con soporte suficiente.")

print(f"\n{'='*60}")
print(f"LOSSY COUNTING — Sub-secuencias de longitud 3")
print(f"{'='*60}")
df_pat3 = tabla_patrones(patrones_3, n_series, 3)
if not df_pat3.empty:
    display(df_pat3)
else:
    print("No se encontraron sub-secuencias de longitud 3 con soporte suficiente.")
    # Bajar umbral para mostrar algo si el corpus es pequeño
    patrones_3_relaxed = {k: v / n_series for k, v in frec_3.items()
                          if v / n_series >= max(SIGMA_MIN * 0.5, 1/n_series)}
    if patrones_3_relaxed:
        print(f"\n  (Con σ_min relajado a {max(SIGMA_MIN*0.5, 1/n_series):.2f}:)")
        display(tabla_patrones(patrones_3_relaxed, n_series, 3))
```

**Sección 8.6 — reemplazar la barra de Lossy Counting por visualización enriquecida:**

```python
# Propósito: visualización interpretada de sub-secuencias frecuentes (Lossy Counting).
# Colores semánticos: verde=mejora, rojo=deterioro, gris=estable, naranja=fluctúa.

def color_tendencia(subsec):
    partes = subsec.split('-')
    mapa = {'Bajo': 0, 'Medio': 1, 'Alto': 2}
    vals = [mapa.get(p, 1) for p in partes]
    if len(vals) < 2: return '#95A5A6'
    if vals[-1] > vals[0]: return '#27AE60'
    if vals[-1] < vals[0]: return '#E74C3C'
    if max(vals) - min(vals) == 0: return '#3498DB'
    return '#E67E22'

# Combinar patrones de longitud 2 y 3 para la visualización
todos_patrones = {}
todos_patrones.update(patrones_2)
todos_patrones.update(patrones_3)

if todos_patrones:
    # Ordenar por soporte descendente, mostrar top 15
    top_p = dict(sorted(todos_patrones.items(), key=lambda x: -x[1])[:15])
    etq = list(top_p.keys())
    sop = list(top_p.values())
    cols = [color_tendencia(e) for e in etq]

    fig, ax = plt.subplots(figsize=(11, max(5, len(top_p) * 0.55)))
    bars = ax.barh(etq[::-1], [s * 100 for s in sop[::-1]],
                   color=cols[::-1], edgecolor='white', height=0.65)

    for bar, (k, v) in zip(bars, list(reversed(list(top_p.items())))):
        cohortes_aprox = round(v * n_series)
        ax.text(bar.get_width() + 0.5,
                bar.get_y() + bar.get_height() / 2,
                f'{v:.0%} (~{cohortes_aprox} de {n_series})',
                va='center', fontsize=8.5)

    ax.set_xlabel('Soporte relativo (%)', fontsize=10)
    ax.set_xlim(0, 115)
    ax.set_title('Sub-secuencias académicas más frecuentes — Lossy Counting\n'
                 'Longitud 2 y 3 | Verde=mejora · Rojo=deterioro · Azul=estable · Naranja=fluctuante',
                 fontsize=11, fontweight='bold')

    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color='#27AE60', label='↑ Mejora'),
        Patch(color='#E74C3C', label='↓ Deterioro'),
        Patch(color='#3498DB', label='→ Estable'),
        Patch(color='#E67E22', label='↕ Fluctúa'),
    ], loc='lower right', fontsize=9)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    plt.tight_layout()
    plt.show()

    # Conectar patrones con las cohortes que los exhiben
    print("\n📋 ¿Qué cohortes muestran cada patrón?")
    print("─" * 55)
    for patron in list(top_p.keys())[:8]:
        cohortes_con_patron = [
            str(row['grupo']) for _, row in series_df.iterrows()
            if patron in str(row.get('secuencia_sax', ''))
        ]
        tend = {True: '↑ Mejora', patron.split('-')[0] > patron.split('-')[-1]: '↓ Deterioro'}.get(
            True, '→ Estable')
        print(f"  '{patron}'  →  {', '.join(cohortes_con_patron[:6])}"
              f"{'...' if len(cohortes_con_patron) > 6 else ''}")
else:
    print("ℹ️  Lossy Counting: sin patrones con el soporte mínimo configurado.")
    print(f"   Corpus de series: {n_series} | ε={EPSILON_LC} | σ_min={SIGMA_MIN}")
    print(f"   Con tan pocas series, todos los patrones son igualmente 'frecuentes'.")
    print(f"   Ver tabla de secuencias SAX completas arriba para la interpretación.")
```

---

## PARTE B — CLARIDAD NARRATIVA EN TODO EL NOTEBOOK

---

### B1 — PRINCIPIO GENERAL DE IMPLEMENTACIÓN

Cada sección del notebook debe seguir el siguiente patrón de tres capas. Las capas **ya existen parcialmente** — lo que falta es la capa de contextualización previa y la de interpretación post-resultado para cada visualización individual:

```
┌─────────────────────────────────────────────────────────┐
│ CAPA 1 — Markdown ANTES del código                      │
│ "¿Qué vamos a hacer y por qué en este momento?"         │
│ Lenguaje: accesible, sin jerga técnica, máx. 3 líneas   │
└─────────────────────────────────────────────────────────┘
          ↓
┌─────────────────────────────────────────────────────────┐
│ CAPA 2 — Celda de código                                │
│ (sin cambios)                                           │
└─────────────────────────────────────────────────────────┘
          ↓
┌─────────────────────────────────────────────────────────┐
│ CAPA 3 — Markdown DESPUÉS del output                    │
│ "¿Qué acabamos de ver? ¿Qué significa para el análisis?"│
│ Conecta el resultado con la pregunta de negocio         │
└─────────────────────────────────────────────────────────┘
```

---

### B2 — CELDAS MARKDOWN A AÑADIR: FASE 4

Añadir las siguientes celdas Markdown en los puntos exactos indicados. No son para reemplazar las existentes — son celdas nuevas que se **insertan**.

---

**INSERTAR antes de la celda de gráfico mensual de evolución (sección 8.1):**

```markdown
### ¿Cómo cambia el rendimiento con el tiempo?

Antes de analizar cohortes por separado, miramos el comportamiento del **puntaje promedio de todos los estudiantes mes a mes**. Esto nos da el contexto global: ¿hay meses de alto rendimiento? ¿El programa mejora a lo largo del tiempo?

La banda sombreada muestra cuánto varían los puntajes dentro de cada mes (a mayor banda, mayor desigualdad entre estudiantes en ese período).
```

---

**INSERTAR después del gráfico mensual y antes de construir `series_df`:**

```markdown
### ¿Qué decidimos analizar y cómo?

El dataset es principalmente estático: casi cada estudiante tiene un único registro (**Rama B**). Esto significa que no podemos seguir a cada persona individualmente en el tiempo.

La solución: agrupar estudiantes por **cohorte** (grupo de inscripción) y calcular el puntaje promedio por fecha para cada cohorte. Así obtenemos **una curva de evolución por cohorte**, que sí podemos comparar.

La tabla siguiente muestra qué agrupaciones tienen suficientes puntos temporales para ser analizadas (mínimo 3 fechas distintas).
```

---

**INSERTAR después de mostrar `series_df` y el histograma de longitudes, antes de PAA:**

```markdown
### Paso 1 de 3 — Simplificación: de curvas complejas a 5 puntos representativos (PAA)

Cada cohorte tiene puntajes en múltiples fechas, pero con diferentes cantidades de registros. Para **comparar cohortes de forma justa**, necesitamos que todas tengan la misma "forma" numérica.

**PAA (Piecewise Aggregate Approximation)** divide cada curva en 5 segmentos iguales y calcula el promedio de cada uno. El resultado: cada cohorte queda representada por **5 números** en lugar de decenas de fechas. Las gráficas siguientes muestran que esta compresión preserva la forma esencial de la curva.
```

---

**INSERTAR después de la tabla de secuencias SAX y antes de la visualización PAA vs original:**

```markdown
### Paso 2 de 3 — Traducción: de números a palabras (SAX)

Con los 5 puntos PAA de cada cohorte, calculamos dos umbrales globales de puntaje (válidos para **todas** las cohortes por igual). Cada uno de los 5 puntos se convierte entonces en una etiqueta:
- 🔴 **Bajo** — puntaje en el tercio inferior del corpus
- 🟡 **Medio** — puntaje en el tercio central
- 🟢 **Alto** — puntaje en el tercio superior

El resultado es una "frase" de 5 palabras por cohorte, como **Alto-Alto-Medio-Alto-Bajo**, que resume su historia de rendimiento de forma legible.
```

---

**INSERTAR después del heatmap SAX y antes del gráfico de frecuencias SAX:**

```markdown
#### ¿Qué revela el mapa de trayectorias?

Cada fila es una cohorte; cada columna es uno de los 5 períodos en que dividimos el tiempo. El color muestra si el puntaje en ese período fue Bajo, Medio o Alto respecto al resto de cohortes.

Cohortes con **muchas celdas verdes** sostienen buen rendimiento a lo largo del tiempo. Cohortes con transiciones de rojo a verde muestran **mejora progresiva**. Cohortes que alternan sin patrón claro son **irregulares**.
```

---

**INSERTAR después del gráfico de frecuencias SAX:**

```markdown
#### ¿Cuántas cohortes comparten el mismo patrón?

La barra más larga indica el patrón de evolución más común entre todas las cohortes. El color indica si ese patrón representa una trayectoria de **mejora** (verde), **deterioro** (rojo), **estabilidad** (azul) o **fluctuación** (naranja).

Un patrón muy frecuente sugiere que hay condiciones estructurales del programa (no accidentales) que llevan a ese tipo de trayectoria.
```

---

**INSERTAR antes de la sección 8.3 (matriz de distancias):**

```markdown
### Paso 3 de 3 — Similitud: ¿qué cohortes se parecen entre sí?

Ahora que cada cohorte es un vector de 5 números (PAA), podemos medir **qué tan parecidas son dos cohortes** usando distancia euclidiana: dos cohortes con la misma trayectoria tendrán distancia 0; dos cohortes opuestas tendrán distancia alta.

El mapa de calor siguiente muestra todas las distancias entre pares de cohortes. **Casillas oscuras (azul)** = cohortes muy similares. **Casillas claras (rojo)** = cohortes con trayectorias muy distintas.
```

---

**INSERTAR después del heatmap de distancias y antes del dendrograma:**

```markdown
#### ¿Cómo leer el dendrograma?

El dendrograma agrupa cohortes de menor a mayor distancia: las que se unen **abajo** (altura baja) son muy parecidas; las que se unen **arriba** se parecen menos. El corte horizontal que usamos define cuántos grupos de trayectoria queremos.

Cada grupo de cohortes comparte una historia de rendimiento similar — aunque sus estudiantes, programas y regiones pueden ser distintos.
```

---

**INSERTAR antes de la sección 8.5 (Lossy Counting):**

```markdown
### Lossy Counting — ¿Qué secuencias de cambio se repiten más?

Dentro de cada secuencia SAX de 5 estados, hay **sub-secuencias de 2 y 3 pasos** que pueden repetirse entre cohortes. Por ejemplo, el patrón "Bajo→Alto" (dos estados consecutivos) puede aparecer en varias cohortes en distintos momentos.

**Lossy Counting** es un algoritmo de conteo aproximado para flujos de datos: identifica cuáles de estas sub-secuencias superan un umbral mínimo de frecuencia (soporte), tolerando un pequeño margen de error controlado (ε = {{EPSILON_LC}}).

> **¿Por qué importa?** Si el patrón "Medio→Bajo" aparece en muchas cohortes, significa que hay un momento estructural de caída en el programa — algo que vale la pena investigar.
```

---

**INSERTAR después del bloque de Lossy Counting (tabla + gráfico) y antes del resumen ejecutivo:**

```markdown
#### Interpretación de los patrones encontrados

Las sub-secuencias más frecuentes describen los "movimientos" típicos de rendimiento entre períodos consecutivos. Un alto soporte (cercano al 100%) en un patrón indica que **casi todas las cohortes** experimentaron ese tipo de transición en algún momento.

Recuerda: con {{n_series}} cohortes, estos resultados son **exploratorios**. No son suficientes para hacer generalizaciones estadísticas, pero sí para identificar tendencias que justifiquen un análisis más profundo con más datos.
```

---

### B3 — AJUSTES TRANSVERSALES DE NARRATIVA EN OTRAS FASES

Estas son modificaciones menores en celdas Markdown ya existentes para mejorar la coherencia expositiva:

**En Fase 0, sección 0.1 — Reemplazar el texto introductorio:**

```markdown
### ¿Cuántos registros tiene cada estudiante?

El primer paso no es limpiar datos — es entender qué tipo de datos tenemos. Hay una diferencia fundamental entre:

- **Dataset longitudinal:** un mismo estudiante tiene múltiples registros a lo largo del tiempo (se puede seguir su evolución).
- **Dataset estático:** cada estudiante aparece una sola vez (es una "foto" del momento).

Esta distinción define todo el análisis posterior: cómo eliminamos duplicados, y si podemos construir series de tiempo individuales o necesitamos agrupar por cohortes. La siguiente celda hace el diagnóstico automáticamente.
```

**En Fase 1, sección 1.5 — Añadir contexto antes de las cuatro estrategias:**

```markdown
#### ¿Por qué probar cuatro estrategias distintas?

Cuando un dato falta, no existe una solución universalmente correcta. Cada estrategia tiene ventajas e inconvenientes según el tipo de variable y el porcentaje de ausencia:

| Estrategia | Cuándo es buena | Riesgo |
|---|---|---|
| **Media** | Variables numéricas simétricas | Distorsiona distribuciones sesgadas |
| **Mediana** | Variables con valores extremos | Subestima variabilidad real |
| **Moda** | Variables categóricas | Sobrerepresenta la categoría dominante |
| **Regresión** | Variables relacionadas con otras columnas | Mayor costo computacional |

Generamos las cuatro versiones y las comparamos estadísticamente. El dataset final (`df_limpio`) usará la estrategia de **regresión logística** para variables binarias, por ser la más informada contextualmente.
```

**En Fase 2, sección 6.2 — Añadir contexto antes del gráfico K-distancia:**

```markdown
#### ¿Cómo elegimos el "radio" de cada grupo?

DBSCAN necesita saber a qué distancia dos estudiantes se consideran "vecinos" para pertenecer al mismo grupo. Este parámetro se llama **eps**. Si eps es muy pequeño, casi todos quedan como ruido. Si es muy grande, todos caen en un único grupo.

El **gráfico K-distancia** es la herramienta estándar para elegirlo: ordena los estudiantes por la distancia a su quinto vecino más cercano. El punto donde la curva "dobla" (el codo) marca el eps óptimo, porque es donde los grupos densos terminan y el ruido comienza.
```

**En Fase 3, sección 7.3 — Añadir contexto antes de ejecutar ECLAT:**

```markdown
#### ¿Cómo funciona ECLAT internamente?

A diferencia de los algoritmos clásicos que leen las transacciones horizontalmente, **ECLAT usa listas verticales de IDs** (TID-lists): para cada característica, guarda el conjunto de estudiantes que la tienen. Encontrar cuántos estudiantes tienen simultáneamente dos características es tan simple como intersectar dos conjuntos — una operación muy eficiente.

El resultado es una lista de "itemsets frecuentes": combinaciones de características que aparecen juntas en al menos el {{MIN_SUPPORT*100:.0f}}% de los registros.
```

---

### B4 — PATRÓN PARA CELDAS DE INTERPRETACIÓN POST-VISUALIZACIÓN

Para cada gráfico que **no tenga ya una celda de interpretación inmediatamente después**, el agente debe añadir una celda Markdown breve con esta estructura:

```markdown
> **¿Qué nos dice este gráfico?**  
> [1-2 frases describiendo el hallazgo principal con datos concretos]  
> [1 frase conectando el hallazgo con la siguiente fase o decisión analítica]
```

**Aplicar este patrón específicamente en:**
- Después del heatmap de valores faltantes (sección 1.4)
- Después de la gráfica comparativa de distribuciones de imputación (sección 1.5.5)
- Después del gráfico K-distancia (sección 6.2)
- Después del scatter PCA de DBSCAN (sección 6.5)
- Después del scatter Soporte-Confianza-Lift de ECLAT (sección 7.5)
- Después del grafo networkx (sección 7.5)

**Ejemplo de implementación para el scatter ECLAT:**

```markdown
> **¿Qué nos dice este gráfico?**  
> Cada punto es una regla: su posición horizontal indica qué tan común es (soporte), la vertical qué tan confiable (confianza), y el tamaño/color qué tan sorprendente es respecto al azar (lift). Las reglas más valiosas están en la esquina superior derecha con color verde oscuro.  
> Las reglas con mayor lift se analizarán en detalle a continuación para identificar qué condiciones sociodemográficas se asocian más al alto rendimiento académico.
```

---

## ORDEN DE IMPLEMENTACIÓN

| Prioridad | ID | Descripción | Dónde |
|---|---|---|---|
| 🔴 1 | A1 | Reemplazar gráfico de trayectorias | Sección 8.6 |
| 🔴 2 | A2 | Reemplazar gráfico SAX por heatmap + barras semánticas | Sección 8.6 |
| 🔴 3 | A3 | Reemplazar Lossy Counting con tabla + visualización enriquecida | Secciones 8.5 y 8.6 |
| 🟠 4 | B2 | Añadir 8 celdas Markdown narrativas en Fase 4 | Sección 8.1–8.5 |
| 🟡 5 | B3 | Ajustar 4 celdas Markdown existentes en Fases 0, 1, 2, 3 | Varias |
| 🟢 6 | B4 | Añadir celdas de interpretación post-gráfico | 6 ubicaciones |

---

## DIRECTRICES PARA EL AGENTE

1. **No tocar** ninguna función utilitaria del bloque de utilidades ni ningún código de Fases 0, 1, 2 o 3 que no esté mencionado explícitamente.
2. En las celdas Markdown de B2, reemplazar `{{EPSILON_LC}}` y `{{n_series}}` con los valores reales de las variables Python correspondientes usando f-strings si la celda es de código, o con los valores conocidos del análisis si es celda Markdown estática.
3. Mantener el estilo visual global (`sns.set_theme`, paletas `viridis`/`coolwarm`/`YlOrRd`). Las paletas semánticas nuevas (verde mejora, rojo deterioro) son excepciones justificadas por su valor comunicativo.
4. Todo texto visible en **español**.
5. Cada celda de código nueva debe iniciar con `# Propósito: ...`.
6. Verificar que `matplotlib.dates` esté disponible (es parte de matplotlib estándar) antes de usar `mdates.DateFormatter`.
7. El `interpretar_sax` y `color_tendencia` son funciones locales de celda — no añadirlas al bloque de utilidades global.

---

*Prompt de mejora focalizado — Fase 4 y coherencia narrativa*  
*Basado en análisis del notebook post-mejoras (versión 2)*