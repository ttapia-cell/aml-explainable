# Protocolo congelado para la evaluación confirmatoria (julio y agosto de 2023)

**Estado: borrador para la auditoría final.** Una vez incorporados los cambios de la auditoría, se fija con su commit y no se modifica antes de ver los resultados de julio y agosto.

## 1. Situación de partida

- Todo lo hecho hasta ahora en los cuadernos 01 a 06b usó junio de 2023 como **conjunto de desarrollo**: sirvió para diseñar controles, reglas y correcciones a lo largo de varias revisiones. Sus resultados son **exploratorios**.
- Por eso esta evaluación es una **validación temporal adicional**, no una prueba completamente independiente del diseño.
- Una confirmación plena requeriría otra realización del simulador o datos externos.
- **Julio y agosto (1-jul a 23-ago-2023; 1.558.821 transacciones, 1.813 ilícitas) no están intactos.** Se usaron en tres sitios:
  - **cuaderno 01:** exploración del dataset completo;
  - **cuaderno 03:** una evaluación de prueba de XGBoost (otra configuración, entrenado hasta mayo) frente a la matriz, con AP 0,792 y 0,050, y detección por tipología;
  - **cuaderno 04:** estadísticas descriptivas con todos los meses (reutilización de cuentas, historial previo de las ilícitas por mes, diferencias de la actividad antes de lavar).
- No se usaron en los cuadernos 03b, 05, 06 ni 06b.
- **Consecuencia para cada hipótesis:**
  - H1 (desempeño de XGBoost) ya tiene un antecedente en esos meses y es la menos confirmatoria;
  - H5 (actividad antes de lavar) tiene un antecedente descriptivo variable por variable en el 04, pero no multivariado;
  - H2, H3 y H4 no se evaluaron nunca en julio y agosto.

## 2. Cortes temporales de la evaluación confirmatoria

Se mantiene la estructura del 03b y se desplaza un mes:

| Período | Uso |
|---|---|
| 7-oct a 5-nov-2022 | Excluido del ajuste (sí cuenta como historial de las variables) |
| 6-nov-2022 a 31-may-2023 | Ajuste |
| Junio 2023 | Parada temprana |
| 1-jul a 23-ago-2023 | **Evaluación confirmatoria** |

Para las comparaciones del cuaderno 05, el emparejamiento del 06 y la regresión logística, junio cumple el papel que tenía mayo: elegir la regularización C de M4 entre {0,01; 0,1; 1; 10}.

## 3. Hipótesis confirmatorias y criterios

Hay cinco hipótesis. Para controlar el error por comparaciones múltiples (Bonferroni, 0,05 / 5), cada una se decide con **intervalos al 99 %** (bootstrap por bloques de 1 día, 1.000 réplicas, sobre los días de julio y agosto) o con un valor p empírico menor que 0,01. Los intervalos al 95 % se reportan además, como información.

| # | Hipótesis (origen) | Criterio de confirmación |
|---|---|---|
| H1 | XGBoost con 22 variables supera ampliamente a la regresión logística con las mismas variables (03b.1, B.6) | Límite inferior del IC99 de AP(M5) − AP(M4) > 0,10 |
| H2 | La ventaja depende de interacciones: el modelo aditivo queda lejos y el de pares se acerca (03b.1 y 05) | (a) Límite inferior del IC99 de AP(M5) − AP(X-d1) > 0,10, **y** (b) AP(X-d2) ≥ 0,85 × AP(M5) |
| H3 | El historial de actividad sin etiquetas previas supera a los predictores de Oni y a Oni con etiquetas demoradas 30 días (05) | (a) Límite inferior del IC99 de AP(N22) − AP(O15) > 0,10, **y** (b) límite inferior del IC99 de AP(N22) − AP(O17-d30) > 0 |
| H4 | Matrices de riesgo con AP equivalente detectan tipologías distintas (03b.1, B.9) | En el conjunto estricto (AP dentro de ±10 % del AP de M1b reajustada), al menos 3 tipologías con un rango de detección con 500 alertas diarias ≥ 20 puntos porcentuales (promedio de 3 semillas de desempate) |
| H5 | La actividad legítima de los emisores antes de su primera participación ilícita se distingue de la de emisores sin participación observada, con emparejamiento y sin variables de volumen (06 y 06b) | V5: AUC ≥ 0,70, límite inferior del IC99 > 0,65, y p empírico < 0,01 con 100 permutaciones dentro de las celdas |

**Diseño de H5 en el período confirmatorio:**
- grupos definidos con todos los datos disponibles hasta el 23-ago;
- emisores disjuntos estratificados por grupo;
- entrenamiento con transacciones anteriores al 1-jun-2023 y evaluación con transacciones de julio y agosto de la otra mitad;
- una transacción por emisor;
- emparejamiento 3:1 por mes × decil de `s_n_tx_30d` × quintil de `s_days_since_first`, con cortes calculados en el entrenamiento;
- 300 árboles;
- semillas de permutación 1000 a 1099.

## 4. Configuraciones fijas

Todo es igual que en los cuadernos 03b.1, 05 y 06b; no se ajusta nada con julio y agosto.

- **XGBoost rápido:** profundidad 6, tasa 0,1, subsample 0,8, colsample 0,8, min_child_weight 5, semilla 42, hasta 600 árboles, parada a los 50.
- **X-d1:** profundidad 1, tasa 0,3, hasta 5.000 árboles, parada a los 200.
- **X-d2:** profundidad 2, tasa 0,1, hasta 3.000 árboles, parada a los 100.
- **M4:** tolerancia 1e-6, 20 % de no ilícitas con peso 5, 3 semillas de submuestreo. Se reporta la semilla 0 y las demás como sensibilidad.
- **Predictores de Oni:** según la reconstrucción del cuaderno 05, con la codificación ordinal ajustada en el período de ajuste.
- **Matriz:** niveles y pesos (M1b) reajustados solo con el período de ajuste. B.9 usa las mismas semillas y conjuntos de pesos del 03b.1.

## 5. Control de validez previo (regla de parada)

Antes de leer cualquier hipótesis se corre el control negativo del 03b.1 (variante A: etiquetas de ajuste y de parada temprana permutadas, 20 semillas). Si alguna semilla cumple AP − prevalencia ≥ 10 % de (AP de M5 − prevalencia), **se detiene la evaluación** y no se interpreta ninguna hipótesis.

## 6. Resultados descriptivos (sin criterio de decisión)

Se reportan sin decidir nada con ellos:
- K*(α) para α = 0,5, 0,2, 0,1 y 0,05, con IC;
- curva de riesgo residual;
- segmentos de emisores vistos y nuevos (S1–S4), de pares (R1/R2) y de emisores con y sin ilícitas previas (L1/L2);
- prevalencia según el historial del emisor;
- N24 − N22 y N24-d30 − N22;
- V4 del 06.

## 7. Código

- La evaluación se ejecuta en un cuaderno nuevo (`07_confirmatoria`), construido después de la auditoría a partir del código de los cuadernos 03b.1, 05 y 06b.
- Los únicos cambios permitidos respecto de ese código son las fechas de corte (sección 2) y las rutas de la caché y del manifiesto (`reports/07_manifiesto.json`).
- El hash del commit del cuaderno 07 se registra aquí **antes** de ejecutarlo.
- Cualquier desviación se reporta en las conclusiones del 07.

## 8. Compromisos

1. Los resultados se reportan completos, **confirmen o no** las hipótesis.
2. No se cambia ningún criterio, configuración ni corte después de ver julio y agosto.
3. Si un error de código impide ejecutar el protocolo tal como está escrito, se corrige solo ese error, se documenta y se reporta.
4. Julio y agosto se usan **una sola vez**.
