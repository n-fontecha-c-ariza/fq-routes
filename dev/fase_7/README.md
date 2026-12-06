# Fase 7. Análisis comparativo y recomendaciones

## Objetivo

- Construir la matriz comparativa de las seis métricas de la Fase 6 con su incertidumbre, sin ponderarlas, para que cada organización priorice el criterio que le importe.
- Describir las fortalezas y limitaciones de cada método y su desempeño esperado en condiciones reales.
- Construir un árbol de decisión orientativo con preguntas binarias sobre las métricas.

Esta fase no vuelve a ejecutar los métodos sobre la muestra sintética ni vuelve a medir. La única ejecución nueva es la prueba con la muestra real del notebook 03, con los parámetros de la Fase 4 sin cambios.

## Insumos

- `fase_6/outputs/` y `fase_6/data/04_silueta_viajes.parquet`.
- `fase_4/outputs/metodo/asignaciones.parquet`, `fase_4/config.yaml` y `fase_4/data/03_autoencoder.pt`.
- `fase_3/outputs/dataset_preparado/` y `fase_3/config.yaml`.
- `fase_2/outputs/muestra_sintetica/verdad_terreno.csv` y `fase_2/outputs/08_validacion.json`.
- `fase_5/outputs/01_revision_rutas.csv`.
- `fase_1/outputs/04_pares_od.csv`.
- `fase_1/data/viajes_od.parquet` y `puntos_limpios.parquet`, solo en el notebook 03. Se leen en memoria, no se guarda ningún intermedio y solo se publican agregados.

El notebook 03 necesita la muestra real a través de `fase_1/data`. Los notebooks 01, 02 y 04 corren con lo publicado.

## Notebooks

Se ejecutan en orden desde `fase_7/notebooks`, porque el 02 y el 04 leen salidas del 01. En el equipo de las autoras la fase completa tardó cerca de 5 minutos.

| Notebook | Qué hace | Guarda |
|---|---|---|
| `01_matriz` | Bootstrap pareado, empates, matriz con orden y valor relativo, índice generalizado | `outputs/01_*` |
| `02_fortalezas_limitaciones` | Métricas por tramo con intervalos de confianza, falsos positivos por longitud, cruces por volumen, fortalezas y limitaciones | `outputs/02_*` |
| `03_condiciones_reales` | Contraste entre la flota sintética y la real, prueba con la muestra real y desempeño esperado | `outputs/03_*` |
| `04_arbol_decision` | Filtros, 256 escenarios, árbol por descarte y árbol completo, validación, sensibilidad y casos de uso | `outputs/04_*` |

Las reglas y umbrales están en `config.yaml` y se fijaron antes de calcular la matriz y el árbol.

## Salidas

| Archivo | Contenido |
|---|---|
| `01_matriz.csv` | Cifra, intervalo de confianza del 95 %, orden con empates y valor relativo por métrica y método |
| `01_matriz.md` | La matriz en Markdown |
| `01_matriz.json` | Índice generalizado, regla de empate y sensibilidad |
| `02_tramos_ic.csv` y `02_falsos_por_largo.csv` | Métricas y falsos positivos por tramo, con intervalos de confianza |
| `02_fortalezas.csv` y `02_fortalezas.json` | Fortalezas, limitaciones y cruces por volumen de cada método |
| `03_contraste_flotas.csv` | Variabilidad dentro de un par frecuente, sintética frente a real |
| `03_prueba_real.csv` | Prueba sin verdad terreno sobre la muestra real, solo agregados |
| `03_orden_real_sintetica.csv` y `03_orden_real_sintetica_largo.csv` | Orden de los métodos en cada muestra |
| `03_desempeno_esperado.csv` | Desempeño esperado de cada método en condiciones reales |
| `04_preguntas.csv` | Las 8 preguntas del árbol con su métrica, corte y justificación |
| `04_escenarios.csv` | Recomendación en cada uno de los 256 escenarios |
| `04_recomendacion_final.csv`, `04_sensibilidad.csv` y `04_casos.csv` | Recomendación final, sensibilidad y casos de uso |
| `04_arbol_completo.mmd` | Árbol completo en Mermaid |
| `04_arbol.json` | Validación, hojas del árbol y casos |
| `figuras/` | 7 figuras |

Esta fase no guarda nada en `data/` porque no genera intermedios y no guarda nada de la muestra real.
