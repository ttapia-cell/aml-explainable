# Detección explicable de lavado de activos

**Problema de negocio.** Los sistemas de monitoreo transaccional basados en reglas generan muchísimas alertas, y la gran mayoría son falsos positivos. Los equipos de cumplimiento gastan su capacidad revisando casos que no son lavado, mientras los patrones complejos pasan sin detectar.

**Qué hace este proyecto.** Compara reglas simples, regresión logística y XGBoost para priorizar alertas, y usa SHAP para explicar cada alerta en el lenguaje de un oficial de cumplimiento: no solo *si* una transacción es sospechosa, sino *por qué*.

**Pregunta central.** Con un presupuesto fijo de alertas que el equipo puede revisar al día, ¿cuánto lavado adicional se captura con un modelo explicable frente a las reglas, y se pueden auditar sus decisiones?

## Datos

SAML-D (Oztas et al., IEEE ICEBE 2023, DOI 10.1109/ICEBE59045.2023.00028): transacciones sintéticas con 12 variables y 28 tipologías (normales y sospechosas), países de alto riesgo y medios de pago de alto riesgo. Solo alrededor del 0,1 % de las transacciones son lavado.

1. Busca "SAML-D" en Kaggle y descarga el CSV (requiere cuenta).
2. Guárdalo como `data/raw/SAML-D.csv`.
3. La primera carga valida el esquema y crea `data/processed/saml_d.parquet`; las siguientes son rápidas.

Para probar el código sin descargar nada: `python tests/make_sample.py` genera una muestra falsa con el mismo esquema.

## Estructura

```
src/data.py                 carga, validación de esquema, caché en Parquet, indicadores básicos
notebooks/01_exploracion    desbalance, señales por categoría, montos, tiempo, tipologías, cuentas
notebooks/02_variables      (pendiente) agregados por cuenta con ventanas pasadas
notebooks/03_modelos        (pendiente) reglas vs. logística vs. XGBoost, división temporal
notebooks/04_explicabilidad (pendiente) SHAP global y ficha explicada por alerta
reports/figures/            gráficos generados
tests/make_sample.py        muestra sintética para pruebas
```

## Decisiones de diseño

- **Sin fuga de información.** `Laundering_type` nunca entra al modelo, solo se usa para interpretar resultados. Los agregados por cuenta se calculan únicamente con transacciones anteriores a la evaluada.
- **Validación temporal.** Se entrena con meses anteriores y se prueba con meses posteriores, como operaría un banco.
- **Métricas adecuadas al desbalance.** PR-AUC y exhaustividad con presupuesto fijo de alertas. No se usa exactitud.

## Cómo correrlo

```bash
python -m venv .venv && source .venv/bin/activate   # en Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook notebooks/01_exploracion.ipynb
```

## Autora

Tamara Tapia Leturné · Ingeniera en Estadística Informática, MBA
