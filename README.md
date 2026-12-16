# Detección explicable de lavado de activos

**Problema de negocio.** Los sistemas de monitoreo transaccional basados en reglas generan muchísimas alertas, y la gran mayoría son falsos positivos. Los equipos de cumplimiento gastan su capacidad revisando casos que no son lavado, mientras los patrones complejos pasan sin detectar.

**Qué hace este proyecto.** Compara una matriz de riesgo al estilo GAFI (la que usaría un oficial de cumplimiento) contra XGBoost para priorizar alertas, y usa SHAP para explicar cada alerta en el lenguaje de cumplimiento: no solo *si* una transacción es sospechosa, sino *por qué*.

**Pregunta central.** Con un presupuesto fijo de alertas que el equipo puede revisar al día, ¿cuánto lavado adicional se captura con un modelo explicable frente a una matriz de factores, y se pueden auditar sus decisiones?

## Datos

SAML-D (Oztas et al., IEEE ICEBE 2023, DOI 10.1109/ICEBE59045.2023.00028): transacciones sintéticas con 12 variables y 28 tipologías (normales y sospechosas), países de alto riesgo y medios de pago de alto riesgo. Solo alrededor del 0,1 % de las transacciones son lavado.

1. Busca "SAML-D" en Kaggle y descarga el CSV (requiere cuenta).
2. Guárdalo como `data/raw/SAML-D.csv`.
3. La primera carga valida el esquema y crea `data/processed/saml_d.parquet`; las siguientes son rápidas.

Para probar el código sin descargar nada: `python tests/make_sample.py` genera una muestra falsa con el mismo esquema.

## Estructura

```
src/data.py                 carga, validación de esquema, caché en Parquet, indicadores básicos
src/features.py             variables por cuenta con ventanas pasadas de 7 y 30 días (polars)
src/build_features.py       calcula las variables en un proceso aparte: python -m src.build_features
src/baseline.py             matriz de riesgo GAFI, métricas, sensibilidad a los pesos
notebooks/01_exploracion    desbalance, señales por categoría, montos, tiempo, tipologías, cuentas
notebooks/02_variables_y_linea_base  variables por cuenta, matriz GAFI, sensibilidad a los pesos
src/model.py                matriz de entrada y entrenamiento de XGBoost
notebooks/03_xgboost_vs_matriz  XGBoost vs. matriz con el mismo presupuesto de alertas, validación y prueba
notebooks/04_explicabilidad (pendiente) SHAP global y ficha explicada por alerta
reports/figures/            gráficos generados
tests/make_sample.py        muestra sintética para pruebas
```

## Decisiones de diseño

- **Sin fuga de información.** `Laundering_type` nunca entra al modelo, solo se usa para interpretar resultados. Los agregados por cuenta se calculan únicamente con transacciones anteriores a la evaluada.
- **Validación temporal.** Se entrena con meses anteriores y se prueba con meses posteriores, como operaría un banco.
- **Métricas adecuadas al desbalance.** PR-AUC y exhaustividad con presupuesto fijo de alertas. No se usa exactitud.
- **Línea base normativa.** La matriz usa los factores de la Recomendación 1 del GAFI (cliente, producto/canal, geografía, transaccionalidad) con niveles fijados a priori. El factor geográfico usa la lista gris del GAFI del 24-feb-2023, fuente externa a los datos. Los pesos se evalúan con pesos iguales, pesos derivados por regresión y 300 combinaciones aleatorias.

## Limitaciones

- **Datos sintéticos.** Los patrones de SAML-D (por ejemplo, qué países son de riesgo) los definieron sus autores al generarlo. Un buen desempeño aquí no garantiza el mismo desempeño con datos reales de un banco.
- **Sin información del cliente.** SAML-D no trae condición de PEP, actividad económica, nacionalidad ni perfil declarado, que son centrales en una matriz de riesgo real. El factor cliente se aproxima con la antigüedad de la cuenta dentro del dataset.
- **Producto y canal se confunden.** Ambos salen de la misma columna (tipo de pago), por eso se tratan como un solo factor.
- **Lavado por comercio exterior.** Over-Invoicing tiene solo 54 casos: no alcanza para un análisis específico de esa tipología.

## Cómo correrlo

```bash
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/01_exploracion.ipynb
```

## Autora

Tamara Tapia Leturné · Ingeniera en Estadística Informática, MBA
