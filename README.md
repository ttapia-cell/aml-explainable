# Detección explicable de lavado de activos

## Summary (English)

**What this is.** An audit of where predictive performance comes from on SAML-D, a public synthetic anti-money-laundering benchmark (Oztas et al., 2023; 9.5 million transactions, about 0.1 % illicit). It compares a simplified FATF-style risk matrix with gradient-boosted trees under a fixed daily review budget. The main contribution is the audit of the benchmark's performance sources, not a general claim that XGBoost beats risk matrices.

**Design.**
- Temporal splits: June 2023 was used as the development set.
- Negative controls with permuted labels.
- Paired bootstrap over blocks of days.
- An evaluation protocol fixed in writing and tagged in git (`protocolo-07`) before July–August 2023 were used, then run once.

**Results on July–August 2023 (notebook 07).** All five pre-specified hypotheses met their criteria. Intervals are 99 % paired bootstrap intervals.
- XGBoost with 22 history features: AP 0.786, against 0.136 for logistic regression on the same features.
- Allowing feature interactions matters under the configurations tested. An additive model reaches AP 0.521; a depth-2 model keeps 96 % of the full model's AP.
- Label-free account-activity history outperforms a reconstruction of a published feature set (AP 0.410), and the same set with 30-day-delayed label history (AP 0.627).
- Risk matrices with similar AP detect different typologies. This criterion is descriptive and was met exactly at its minimum of three typologies.
- Legitimate activity of senders before their first observed illicit involvement is distinguishable from matched senders without it, with explicit volume and age features removed: AUC 0.801 [0.770; 0.831], within-cell permutation p = 0.0099.

**Limitations.**
- The negative control is amber: a small, unexplained association with permuted labels.
- July–August had been explored earlier, so this is an additional temporal validation, not an independent confirmation.
- Results hold within one realization of the simulator only.

**Language.** Notebooks and detailed notes are in Spanish. Start with this README, `reports/protocolo_congelado.md` (the fixed protocol) and `notebooks/07_confirmatoria.ipynb` (conclusions at the end).

**License.** Code under the MIT License (see `LICENSE`). The SAML-D data is not included; download it from Kaggle under its own terms and cite Oztas et al. (2023).

---


**Problema de negocio.** Los sistemas de monitoreo transaccional basados en reglas generan muchísimas alertas, y la gran mayoría son falsos positivos. Los equipos de cumplimiento gastan su capacidad revisando casos que no son lavado, mientras los patrones complejos pasan sin detectar.

**Qué hace este proyecto.** Compara una matriz de riesgo simplificada, inspirada en el enfoque basado en riesgos del GAFI, contra XGBoost para priorizar alertas con un presupuesto fijo de revisión. Además audita de dónde sale el desempeño en SAML-D: historial de cuentas, interacciones y la actividad de las cuentas antes de lavar (cuadernos 04 a 06b). La contribución principal es la **auditoría de las fuentes de desempeño de un benchmark sintético**, no una superioridad general de XGBoost sobre las matrices de riesgo. La explicación con SHAP queda para una etapa posterior.

**Pregunta central.** Con un presupuesto fijo de alertas que el equipo puede revisar al día, ¿cuánto lavado adicional se captura con un modelo frente a una matriz de factores, y de dónde viene esa diferencia?

## Estado

| Cuaderno | Estado |
|---|---|
| 01 · Exploración | Hecho |
| 02 · Variables por cuenta y matriz de línea base | Hecho; cifras por actualizar tras la revisión técnica |
| 03 · XGBoost frente a la matriz | Hecho; cifras por actualizar tras la revisión técnica |
| 03b · Controles de validez (etiquetas permutadas, ablación, cuentas no vistas, calentamiento, igual información, incertidumbre, capacidad, estabilidad por tipología). Versión 03b.1 tras la tercera auditoría | Hecho |
| 04 · Historial de cuentas y huella del generador (descriptivo) | Hecho |
| 05 · Comparación con Oni (2026) bajo el mismo protocolo; modelo aditivo; prueba del clasificador | Hecho |
| 06 · Prueba del clasificador con volumen controlado | Hecho (control de V1–V3 fallido; ver 06b) |
| 06b · Control corregido por permutación dentro de celdas (protocolo registrado antes) | Hecho |
| Protocolo del 07 (v2, tras la auditoría final: 84/100) | Fijado: etiqueta `protocolo-07` (`2c3a2ba`) |
| 07 · Validación temporal adicional con protocolo fijado antes de ejecutar (julio y agosto) | Hecho: H1, H2, H3 y H5 cumplen los criterios inferenciales; H4, el descriptivo, sin margen; control negativo en ámbar |
| SHAP | Después del 07 |

## Datos

SAML-D (Oztas et al., IEEE ICEBE 2023, DOI 10.1109/ICEBE59045.2023.00028): transacciones sintéticas con 12 variables y 28 tipologías (normales y sospechosas), países de alto riesgo y medios de pago de alto riesgo. Solo alrededor del 0,1 % de las transacciones son lavado.

1. Busca "SAML-D" en Kaggle y descarga el CSV (requiere cuenta).
2. Guárdalo como `data/raw/SAML-D.csv`.
3. La primera carga valida el esquema, imprime un reporte de calidad (faltantes, montos no positivos, duplicados) y crea `data/processed/saml_d.parquet`; las siguientes son rápidas.

Para probar el código sin descargar nada: `python tests/make_sample.py` genera una muestra falsa con el mismo esquema.

## Estructura

```
src/data.py                 carga, validación, reporte de calidad, caché en Parquet
src/features.py             variables por cuenta con ventanas pasadas de 7 y 30 días (polars)
src/build_features.py       calcula las variables en un proceso aparte: python -m src.build_features
src/baseline.py             matriz de riesgo simplificada, métricas, sensibilidad a los pesos
src/model.py                matriz de entrada y entrenamiento de XGBoost
notebooks/01_exploracion    desbalance, señales por categoría, montos, monedas, tiempo, tipologías, cuentas
notebooks/02_variables_y_linea_base  variables por cuenta, matriz de línea base, sensibilidad a los pesos
notebooks/03_xgboost_vs_matriz  XGBoost vs. matriz con el mismo presupuesto de alertas, validación y prueba
src/validation.py           cortes, corridas con caché, bootstrap por bloques de días, permutaciones, segmentos
notebooks/03b_validacion    controles de validez del resultado
notebooks/04_historial_y_generador  actividad de las cuentas antes de lavar, reutilización, historial (descriptivo)
notebooks/05_comparacion_oni  predictores de Oni (2026), etiquetas previas, modelo aditivo, prueba del clasificador
notebooks/06_clasificador_controlado  prueba del clasificador emparejada por volumen y antigüedad
notebooks/06b_control_permutacion  control por permutación dentro de celdas
reports/06b_protocolo.md    protocolo del 06b, registrado antes de ejecutarlo
reports/protocolo_congelado.md  protocolo del cuaderno 07 (julio y agosto)
notebooks/07_confirmatoria  validación temporal adicional en julio y agosto
reports/07_resultados.json  resultados del 07, sin redondear
tests/test_features.py      pruebas: solo pasado, transacciones simultáneas, invariancia al futuro, alineación
tests/test_validation.py    pruebas: AP contra sklearn, bootstrap vectorizado, caché firmada, curva de capacidad
tests/make_sample.py        muestra sintética para pruebas
reports/03b_manifiesto.json huellas del dataset, del código y de cada modelo del cuaderno 03b
reports/03b1_notas_implementacion.md  cambios del 03b.1, equivalencias verificadas y pruebas
```

## Decisiones de diseño

- **Variables solo con pasado.** Los agregados por cuenta usan únicamente transacciones con fecha **estrictamente anterior**; las operaciones del mismo segundo no se cuentan entre sí. `tests/test_features.py` verifica que calcular con el dataset completo o truncado dé lo mismo para las transacciones anteriores al corte.
- **Alineación verificada.** El archivo de variables guarda fecha, emisor, receptor y monto de cada fila, y un manifiesto con la huella SHA-256 del dataset fuente y del código que las calcula. Al leerlas se comprueba todo antes de usarlas; si algo cambió, se recalculan.
- **Caché firmada.** Cada modelo del cuaderno 03b guarda una huella de lo que lo determina (dataset, código, columnas, etiquetas, cortes, hiperparámetros); un resultado solo se reutiliza si la huella coincide.
- **Sin la etiqueta ni la tipología como variables.** `Laundering_type` solo se usa para interpretar resultados. Tampoco entran números de cuenta ni fechas.
- **Validación temporal.** Cuaderno 03 y anteriores: entrenamiento hasta mayo de 2023, validación en junio, prueba en julio y agosto. Cuadernos 03b a 06b: ajuste del 6-nov-2022 al 30-abr-2023, parada temprana en mayo, evaluación en junio (conjunto de desarrollo). Cuaderno 07: ajuste del 6-nov-2022 al 31-may-2023, parada temprana en junio, evaluación única en julio y agosto con el protocolo fijado.
- **Métricas para el desbalance.** Average Precision (AP) de scikit-learn y exhaustividad y precisión con 100 y 500 alertas por día. La parada temprana de XGBoost usa su `aucpr`, que integra la curva de otra forma.
- **Monto en unidades del simulador.** En las 13 monedas de pago, la mediana del monto está entre 0,99 y 1,25 veces la mediana global (cuaderno 01, sección 3b). Eso es compatible con una unidad común, pero no lo demuestra: el simulador podría generar montos parecidos y asignar la moneda después. `Amount` se trata como "unidades del simulador" y no se atribuye significado económico a sumas entre monedas. Quitar todas las variables de monto no produce una pérdida concluyente de AP en junio (cuaderno 03b); eso no demuestra que no tengan efecto.
- **Alertas en lote diario.** Se simula un proceso al cierre del día: se puntúan todas las operaciones del día y se revisan las k más altas. No representa alertas en tiempo real.
- **Matriz de línea base.** Cuatro factores (cliente, producto/canal, geografía, transaccionalidad) con niveles 1-3 fijados a priori. Es de diseño propio: ni el GAFI ni la norma ecuatoriana fijan factores, escalas, cortes ni pesos. El factor geográfico usa la lista gris del GAFI **vigente en la fecha de cada transacción**. Los pesos se evalúan con pesos iguales, con una regresión logística restringida a pesos no negativos y con 300 combinaciones aleatorias.

## Limitaciones

- **Datos sintéticos.** SAML-D sale de un simulador basado en agentes y tipologías. El modelo puede aprender firmas del generador; un buen desempeño aquí no garantiza el mismo desempeño con datos reales de un banco.
- **Prueba no independiente del diseño.** La exploración del cuaderno 01 usó el dataset completo, incluidos los meses de prueba, y orientó el diseño de variables. La prueba es independiente del entrenamiento del modelo, pero no de las decisiones del proyecto. Además, junio se usó en tres rondas de auditoría para diseñar controles y reglas: es un conjunto de **desarrollo**. Julio y agosto ya se usaron en los cuadernos 01, 03 y 04; se usaron una sola vez con el protocolo del 07, como validación temporal adicional, no como confirmación independiente. Con una sola realización del simulador no hay un conjunto confirmatorio.
- **Sin información del cliente.** SAML-D no trae condición de PEP, actividad económica, nacionalidad ni perfil declarado. El factor cliente se aproxima con la antigüedad de la cuenta dentro del dataset.
- **Producto y canal se confunden.** Ambos salen de la misma columna (tipo de pago), por eso se tratan como un solo factor.
- **Unidad de evaluación.** Se evalúan transacciones, no casos ni cuentas: varias alertas pueden pertenecer a un mismo caso.
- **Cuentas nuevas no evaluables.** En junio 2023 ninguna transacción ilícita proviene de un emisor no visto antes de junio, así que el desempeño en cuentas nuevas no se puede medir con ese mes; no se generaliza a todo el dataset. Puede ser una regla del generador que el modelo aprovecha a través de las variables de actividad (cuaderno 03b, B.3b).
- **Comparación asimétrica.** XGBoost recibe 22 variables y la matriz 4 factores: la diferencia mezcla información, representación y algoritmo. El cuaderno 03b la separa con modelos que cambian una sola cosa a la vez: con los mismos 4 factores el algoritmo aporta poco; con las 22 variables, una logística llega a 0,10, un modelo aditivo no lineal a 0,41 y uno con interacciones de a pares a 0,72 (93 % de XGBoost completo).
- **Lavado por comercio exterior.** Over-Invoicing tiene solo 54 transacciones ilícitas en todo el dataset (6 en junio): no alcanza para un análisis específico de esa tipología.

## Cómo correrlo

```bash
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest tests
jupyter notebook notebooks/01_exploracion.ipynb
```

## Autora

Tamara Tapia Leturné · Ingeniera en Estadística Informática, MBA
