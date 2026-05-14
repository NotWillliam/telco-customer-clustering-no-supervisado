# Segmentación de Perfiles de Clientes Telco — Aprendizaje No Supervisado

## 1. Resumen del problema

Este proyecto aplica técnicas de **aprendizaje no supervisado** sobre el dataset **Telco Customer Churn** con el objetivo de identificar perfiles de clientes de una empresa de telecomunicaciones. El análisis busca agrupar clientes según variables demográficas, tipo de contrato, servicios contratados, antigüedad y comportamiento de facturación.

Aunque el dataset contiene la variable `Churn`, esta se utiliza únicamente como **referencia de interpretación** para evaluar qué tan riesgoso es cada segmento. No se usa como variable de entrenamiento en los modelos de clustering, ya que en un problema no supervisado no se debe entrenar con la etiqueta real.

## 2. Objetivo

Identificar segmentos de clientes que permitan apoyar decisiones de negocio como:

- campañas de retención,
- estrategias de fidelización,
- ofertas personalizadas,
- análisis de clientes con mayor riesgo de abandono.

## 3. Dataset

- **Archivo:** `data/Telco-Customer-Churn.csv`
- **Registros originales:** 7.043 clientes
- **Registros usados después de limpieza:** 7.032 clientes
- **Variables originales:** 21 columnas
- **Fuente:** IBM / Kaggle Telco Customer Churn

El dataset contiene información como:

- antigüedad del cliente (`tenure`),
- cargos mensuales (`MonthlyCharges`),
- cargos totales (`TotalCharges`),
- tipo de contrato,
- método de pago,
- servicios contratados,
- variable de abandono (`Churn`).

## 4. Estructura del repositorio

```text
.
├── README.md
├── requirements.txt
├── data/
│   └── Telco-Customer-Churn.csv
├── notebooks/
│   └── ACTIVIDAD3_GRUPO_9_NoSupervisado.ipynb
├── src/
│   └── telco_unsupervised_analysis.py
└── results/
    ├── figures/
    │   ├── kmeans_elbow_silhouette.png
    │   ├── kmeans_cluster_profiles.png
    │   ├── model_comparison_pca.png
    │   └── pca_variance.png
    └── metrics/
        ├── dbscan_grid_search.csv
        ├── kmeans_cluster_profiles.csv
        ├── kmeans_k_selection.csv
        ├── model_comparison.csv
        └── pca_metrics.csv
```

## 5. Metodología

### 5.1 Limpieza de datos

Se realizó el siguiente preprocesamiento:

1. Carga del dataset original.
2. Conversión de `TotalCharges` a variable numérica.
3. Eliminación de registros con `TotalCharges` vacío o no numérico.
4. Eliminación de `customerID`, porque es un identificador sin valor predictivo.
5. Separación de `Churn` para usarlo solo como referencia de interpretación.

### 5.2 Codificación y escalamiento

Las variables categóricas fueron transformadas mediante **One-Hot Encoding**. Luego, todas las variables fueron escaladas con **StandardScaler** para evitar que variables con rangos altos, como `TotalCharges`, dominen el cálculo de distancias.

### 5.3 Reducción de dimensionalidad con PCA

Se aplicó **PCA** para visualizar los datos en 2 dimensiones y analizar la varianza explicada.

Resultados principales de PCA:

| Métrica | Valor |
|---|---:|
| Componentes para explicar 80% de varianza | 10 |
| Componentes para explicar 95% de varianza | 17 |
| Varianza explicada por los 2 primeros componentes | 45.17% |

### 5.4 Clustering con K-means

Se evaluaron distintos valores de `K` mediante:

- método del codo,
- Silhouette Score,
- criterio de negocio.

Aunque valores bajos de `K` pueden mostrar mejor separación general, se seleccionó **K = 4** porque permite construir perfiles más interpretables para el negocio.

### 5.5 Clustering con DBSCAN

Se aplicó **DBSCAN** sobre el espacio reducido de PCA 2D. Este modelo permite identificar agrupaciones por densidad y detectar puntos de ruido. Se probaron diferentes combinaciones de `eps` y `min_samples`.

Parámetros finales usados:

- `eps = 0.7`
- `min_samples = 10`

## 6. Resultados y métricas

### 6.1 Comparación de modelos

| Modelo | Clusters | Puntos de ruido | Silhouette | Espacio evaluado |
|---|---:|---:|---:|---|
| K-means | 4 | 0 | 0.2290 | features escaladas |
| DBSCAN | 2 | 0 | 0.6918 | PCA 2D |

**Nota importante:** el Silhouette de K-means y DBSCAN no debe compararse de forma totalmente directa, porque K-means fue evaluado sobre todas las variables escaladas, mientras que DBSCAN fue evaluado sobre PCA 2D.

### 6.2 Perfiles identificados con K-means

| Cluster | Perfil sugerido | Clientes | Antigüedad media | Cargo mensual | Churn | Interpretación |
|---:|---|---:|---:|---:|---:|---|
| 0 | Cliente básico estable | 1.520 | 30.67 meses | 21.08 | 7.4% | Clientes de bajo gasto, sin fibra óptica, con bajo abandono. |
| 1 | Cliente intermedio vulnerable | 680 | 31.83 meses | 41.99 | 25.0% | Segmento medio, con churn moderado y contratos mensuales en más de la mitad de casos. |
| 2 | Cliente nuevo de alto riesgo | 2.733 | 15.54 meses | 73.97 | 46.7% | Clientes recientes, alto uso de fibra, contratos mensuales y mayor probabilidad de abandono. |
| 3 | Cliente premium consolidado | 2.099 | 55.87 meses | 91.91 | 14.8% | Clientes antiguos, alto gasto mensual y total, con mejor estabilidad. |

## 7. Resultados visuales

Los gráficos generados se encuentran en `results/figures/`:

- `pca_variance.png`: varianza acumulada por componentes PCA.
- `kmeans_elbow_silhouette.png`: selección de K usando codo y Silhouette.
- `model_comparison_pca.png`: comparación visual K-means vs DBSCAN en PCA 2D.
- `kmeans_cluster_profiles.png`: mapa de calor con características de los clusters.

Las métricas exportadas se encuentran en `results/metrics/`.

## 8. Reflexión y comunicación

### 8.1 ¿Qué tipo de perfiles se pueden identificar?

Se identifican cuatro perfiles principales:

1. **Clientes básicos estables:** tienen cargos bajos, poca contratación de servicios avanzados y una tasa de churn reducida.
2. **Clientes intermedios vulnerables:** presentan gasto medio y una tasa de churn moderada, por lo que podrían beneficiarse de campañas de retención temprana.
3. **Clientes nuevos de alto riesgo:** son el segmento más crítico, con contratos mensuales, mayor presencia de fibra óptica, baja antigüedad y la tasa de abandono más alta.
4. **Clientes premium consolidados:** tienen mayor antigüedad y cargos altos, por lo que representan clientes valiosos para estrategias de fidelización y beneficios exclusivos.

### 8.2 ¿Qué diferencias clave surgieron entre los modelos?

**K-means** generó cuatro segmentos más interpretables para negocio. Es útil cuando se desea asignar todos los clientes a un grupo definido y construir perfiles comerciales claros. Sin embargo, requiere seleccionar previamente el número de clusters y tiende a favorecer grupos compactos o esféricos.

**DBSCAN** identificó dos agrupaciones principales en PCA 2D y no detectó ruido con los parámetros finales. Su ventaja es que no requiere definir `K` y puede detectar outliers, pero depende mucho de la elección de `eps` y `min_samples`. Además, al aplicarse sobre PCA 2D, su resultado está condicionado por la reducción de dimensionalidad.

**PCA** ayudó a reducir la dimensionalidad y visualizar la estructura global de los datos, aunque dos componentes no capturan toda la información del dataset.

### 8.3 ¿Qué limitaciones encontraron y cómo las abordarían?

| Limitación | Descripción | Cómo abordarla |
|---|---|---|
| Alta dimensionalidad | El One-Hot Encoding aumenta el número de variables y puede afectar las distancias. | Probar PCA antes de clustering o usar técnicas para datos mixtos como distancia de Gower. |
| Sensibilidad a escalamiento | K-means y DBSCAN dependen de distancias. | Mantener escalamiento y comparar con otros métodos de normalización. |
| Selección de K | El método del codo no siempre muestra un punto claro. | Combinar métricas, visualización y criterio de negocio. |
| Sensibilidad de DBSCAN | Pequeños cambios en `eps` pueden cambiar los clusters. | Realizar búsqueda sistemática de parámetros y validar estabilidad. |
| Interpretación de PCA 2D | Dos componentes explican 45.17% de la varianza, por lo que hay información no visible en el gráfico. | Complementar PCA 2D con análisis sobre más componentes. |
| Variable Churn | Si se usa `Churn` en el entrenamiento, se produce fuga de información. | Excluir `Churn` del entrenamiento y usarlo solo para perfilar clusters. |

## 9. Conclusiones

El análisis permitió identificar segmentos relevantes de clientes en telecomunicaciones. El cluster más importante desde el punto de vista comercial es el de **clientes nuevos de alto riesgo**, porque concentra la mayor tasa de churn, alta presencia de contratos mensuales y cargos elevados. Este grupo debería priorizarse en campañas de retención.

K-means resultó más útil para crear perfiles accionables de negocio, mientras que DBSCAN sirvió como comparación basada en densidad. PCA fue clave para visualizar los datos y entender que existe estructura, aunque no toda la variabilidad puede representarse en dos dimensiones.

Como trabajo futuro, se recomienda probar otras técnicas de clustering, como clustering jerárquico, Gaussian Mixture Models o métodos basados en distancia de Gower para datos mixtos. También se podría validar la estabilidad de los clusters y analizar estrategias específicas de retención para cada segmento.

## 10. Cómo ejecutar el proyecto

Crear un entorno virtual e instalar dependencias:

```bash
python -m venv .venv
source .venv/bin/activate  # Linux/Mac
# .venv\Scripts\activate   # Windows
pip install -r requirements.txt
```

Ejecutar el análisis:

```bash
python src/telco_unsupervised_analysis.py
```

Los resultados se guardarán automáticamente en:

```text
results/figures/
results/metrics/
```
## Integrantes

- Grupo 9
- Integrantes: WILLIAM ANTONIO ANDRADE CASANOVA, HENRY EDUARDO MEDINA CASTILLO, ANTHONY WILLIAM MADEZCO POSADA
