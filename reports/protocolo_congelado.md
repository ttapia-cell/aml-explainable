# Protocolo del cuaderno 07: validación temporal adicional con protocolo fijado antes de ejecutar (julio y agosto de 2023)

**Versión 2.** Incorpora la auditoría final (puntaje 84/100, veredicto "congelar con cambios"): se aplican los hallazgos 1–12 y 14–21, y se rechaza el 13 con evidencia (sección 10). El protocolo se fija con la etiqueta git `protocolo-07`. El commit del cuaderno 07 se registra en la sección 9 **antes** de ejecutarlo con los datos reales.

## 1. Alcance y limitaciones de partida

- **Junio de 2023 fue el conjunto de desarrollo** de los cuadernos 03b a 06b: se usó para diseñar controles, reglas y correcciones a lo largo de varias rondas de revisión. Sus resultados son exploratorios.
- **Julio y agosto (1-jul a 23-ago-2023) no están intactos.** Se usaron antes en tres cuadernos:
  - **01:** exploración del dataset completo.
  - **03:** evaluación de XGBoost (otra configuración, entrenado hasta mayo) frente a la matriz, con AP de 0,792 y 0,050; incluyó detección por tipología.
  - **04:** estadísticas descriptivas con todos los meses: reutilización de cuentas, porcentaje de emisores con participación ilícita previa (60,3 % en julio, 61,7 % en agosto) y diferencias de la actividad legítima antes de la primera ilícita.
- **Información ya observada en julio y agosto, por hipótesis:**

| Hipótesis | Qué ya se observó | Consecuencia |
|---|---|---|
| H1 | AP del XGBoost del 03 | Ya se conoce el desempeño aproximado de un comparador |
| H2 | Solo el desempeño general del modelo completo | Contraste nuevo, aunque no independiente del diseño |
| H3 | Frecuencia de emisores con participación ilícita previa | Se observó información relevante para la hipótesis, no la comparación |
| H4 | Detección por tipología (03); reutilización y composición de cuentas (04) | El análisis de sensibilidad es nuevo; el comportamiento de las tipologías no |
| H5 | Diferencias univariadas de actividad antes de la primera ilícita (04) | Es una extensión multivariada de una pregunta ya explorada |

- **Consecuencia.** El cuaderno 07 es una **validación temporal adicional con protocolo fijado antes de ejecutar**, no una confirmación independiente ni una evaluación ciega. Ninguna hipótesis queda invalidada por ello, pero ninguna se presentará como confirmada de forma independiente. La confirmación externa queda para otra realización del simulador o para otro dataset.

## 2. Cortes temporales

Los cortes superiores son exclusivos:

| Período | Uso |
|---|---|
| 7-oct a 5-nov-2022 | Excluido del ajuste; sí cuenta como historial de las variables |
| 6-nov-2022 a 31-may-2023 | Ajuste (`FIT_END = 2023-06-01`) |
| Junio de 2023 | Parada temprana y elección de la regularización C de M4 entre {0,01; 0,1; 1; 10} (`ES_END = 2023-07-01`) |
| 1-jul a 23-ago-2023 | Evaluación (`EVAL_END = 2023-08-24`) |

**Verificación obligatoria antes de calcular cualquier métrica:** la evaluación debe contener exactamente 1.558.821 transacciones y 1.813 ilícitas. Si no coincide, el cuaderno se detiene.

## 3. Inferencia

- **Unidad de remuestreo para H1–H3.** Bootstrap pareado por bloques móviles de días consecutivos:
  - Análisis principal: bloques de **3 días**.
  - Sensibilidad: bloques de 1 y de 7 días.
  - 10.000 réplicas, semilla 2027. Las mismas réplicas se usan para todos los contrastes y todos los modelos.
- **Unidad de remuestreo para H5.** Bootstrap por emisor; como hay una transacción por emisor, equivale a remuestrear filas. 10.000 réplicas, semilla 2028.
- **Intervalos.** Al 99 %, con percentiles 0,5 y 99,5. Las decisiones se toman con los valores sin redondear. Los intervalos al 95 % se reportan solo como información.
- **Interpretación.** Los intervalos representan incertidumbre condicionada a los modelos entrenados y a esta realización del simulador. Con 54 días de evaluación, ningún tamaño de bloque garantiza una cobertura exacta.
- **Multiplicidad.** H1, H2, H3 y H5 son los cuatro contrastes principales, cada uno a un nivel nominal del 1 %. En H2 y H3 deben cumplirse las dos condiciones a la vez, así que el nivel no se divide entre ellas. H4 queda fuera de esta familia. El procedimiento se describe como "corrección conservadora por multiplicidad a nivel nominal, condicionada a los supuestos de inferencia y a las limitaciones de independencia del dataset". No se afirma un control exacto del error familiar del 5 %.

## 4. Regla de parada previa: control negativo

Se repite el control del 03b.1 con los cortes del 07:
- variante A: etiquetas de ajuste y de parada temprana permutadas, semillas 1–20;
- variante B: etiquetas de ajuste permutadas y número fijo de árboles igual al de M5 en el 07, semillas 101–110.

Para cada una de las 30 semillas se calcula el p empírico con 500 permutaciones de las etiquetas de evaluación dentro de cada día.

| Estado | Criterio | Acción |
|---|---|---|
| **Rojo** | En alguna semilla, AP − prevalencia ≥ 0,01, **o** AP − prevalencia ≥ 0,10 × (AP de M5 − prevalencia) | No se interpreta ninguna hipótesis |
| **Ámbar** | Sin rojo, y al menos el 25 % de las 30 semillas con p < 0,01 en el nulo por día | Se evalúan las hipótesis y se reporta la asociación no explicada como limitación; no se afirma ausencia de fugas |
| **Verde** | Ninguno de los anteriores | Se continúa según lo previsto |

En junio, este control habría quedado en ámbar.

## 5. Hipótesis y reglas de decisión

Cada hipótesis tiene tres resultados posibles: **cumple el criterio**, **no cumple el criterio** y **no evaluable** (por fallo de un control, observaciones insuficientes o un requisito metodológico incumplido). No cumplir un umbral no demuestra la hipótesis contraria.

Los márgenes (0,10 y 0,01 de AP; 90 %; 20 puntos) son **convencionales**, fijados durante la fase de desarrollo. No se derivan de teoría estadística ni de criterios regulatorios de AML, y no se cambiarán después de ejecutar el 07.

| # | Hipótesis | Regla de decisión (límites inferiores de IC99 pareados, bloques de 3 días) |
|---|---|---|
| **H1** | XGBoost con 22 variables (M5) supera ampliamente a la regresión logística con las mismas variables (M4) | inf[AP(M5) − AP(M4)] > 0,10 |
| **H2** | Con las configuraciones evaluadas, el modelo aditivo (X-d1) presenta una desventaja considerable respecto de M5, mientras que un modelo con interacciones de hasta dos variables (X-d2) conserva al menos el 90 % del AP de M5 | inf[AP(M5) − AP(X-d1)] > 0,10 **y** inf[AP(X-d2) − 0,90·AP(M5)] > 0 |
| **H3** | El historial de actividad sin etiquetas previas (N22) supera a los predictores de Oni (O15) y a Oni con etiquetas demoradas 30 días (O17-d30) | inf[AP(N22) − AP(O15)] > 0,10 **y** inf[AP(N22) − AP(O17-d30)] > 0,01 |
| **H5** | La actividad legítima de los emisores antes de su primera participación ilícita observada se distingue de la de emisores sin participación observada, con emparejamiento y sin variables explícitas de volumen ni antigüedad (V5) | AUC ≥ 0,70 **y** inf IC99 (por emisor) > 0,65 **y** p empírico < 0,01 **y** fracción media de etiquetas modificadas por las permutaciones ≥ 0,20 |

**H2.** Se describe como la utilidad de permitir interacciones bajo estas configuraciones, que también difieren en tasa de aprendizaje, presupuesto de árboles y parada temprana. No se presenta como mecanismo causal. Si X-d1 agota su presupuesto de árboles, se reporta el contraste, pero la interpretación sobre la capacidad del modelo aditivo se declara inconclusa.

**H3.** La demora de 30 días se aplica al historial de etiquetas usado como predictor; no es una simulación completa de aprendizaje con etiquetas tardías.

**H4: hipótesis de reproducción descriptiva, preespecificada y fuera de la familia inferencial.** Se cumple si al menos 3 tipologías tienen un rango de detección ≥ 20 puntos porcentuales dentro de la **banda de similitud** de AP de ±10 % respecto de M1b reajustada.
- Detección con 500 alertas diarias, promedio de 3 semillas de desempate.
- Se usa el mismo procedimiento de generación de pesos del 03b.1 (grilla de paso 0,1, 200 combinaciones al azar y 200 locales alrededor de M1b), con las mismas semillas. Los pesos locales cambian porque dependen de M1b reajustada.
- Si la banda contiene menos de 5 combinaciones, H4 es no evaluable.
- Se reporta el denominador (transacciones ilícitas) de cada tipología.
- No se usa la expresión "AP estadísticamente equivalente".

## 6. Diseño de H5: entrenamiento con información disponible antes de julio

Es igual al 06b, excepto en cinco puntos:

1. **Partición de emisores sin usar etiquetas.** Un emisor va a entrenamiento si el último dígito hexadecimal de SHA-256(número de cuenta) es par, y a evaluación en caso contrario. No se estratifica por grupo.
2. **Grupos de entrenamiento con información anterior al 1-jul-2023.** t0 es la primera participación ilícita (como emisor o receptor) anterior al 1-jul.
   - A: transacciones legítimas del emisor con fecha ≥ 6-nov-2022, < 1-jun-2023 y < t0.
   - B: emisores sin participación ilícita antes del 1-jul, con transacciones del mismo rango de fechas.
3. **Grupos de evaluación con información anterior al 24-ago-2023.** Se recalcula t0 con todas las ilícitas hasta esa fecha.
   - A: transacciones legítimas del 1-jul al 23-ago con fecha < t0.
   - B: emisores sin participación ilícita hasta el 23-ago, con transacciones del 1-jul al 23-ago.
4. **Mínimo de observaciones.** H5 es no evaluable si la evaluación tiene menos de 30 emisores A, o si falta alguna de las dos clases (A o B) en entrenamiento o en evaluación. Se reporta el motivo concreto. En junio había más de 150 emisores A.
5. **Seguimiento distinto.** Los períodos de seguimiento de entrenamiento y evaluación son distintos. Algunos emisores B de entrenamiento serán A más adelante, y algunos B de evaluación podrían lavar después del 23-ago. Se reporta cuántos B de entrenamiento pasan a A antes del 24-ago, sin reclasificarlos.

**Igual que en el 06b:**
- Una transacción por emisor, elegida con semilla.
- Emparejamiento 3:1 por mes × decil de `s_n_tx_30d` × quintil de `s_days_since_first`, con cortes calculados en el entrenamiento (A ∪ B).
- Mismos hiperparámetros y 300 árboles.
- V5 = V4 sin las 5 variables de volumen y antigüedad. V4 se reporta como descriptivo.

**Control por permutación:**
- Se permutan las etiquetas de entrenamiento dentro de cada celda, con semillas 1000–1099, y se reentrena V5 cada vez con la misma muestra.
- p = (1 + n.º de AUC nulos ≥ AUC observado) / 101.
- Se reporta la fracción media de etiquetas modificadas. Si es menor que 0,20, H5 es no evaluable, y los estratos no se modifican para remediarlo.
- Que cambie el 20 % de las etiquetas comprueba que el intercambio es efectivo, pero no demuestra intercambiabilidad. El p se interpreta bajo ese supuesto, que puede estar afectado por las relaciones entre cuentas.
- V5 elimina las variables explícitas de volumen y antigüedad, no toda la información indirectamente relacionada con ellas.

## 7. Configuraciones fijas

No se ajusta nada con julio y agosto.

- **M5 / N22:** XGBoost rápido: profundidad 6, tasa 0,1, subsample 0,8, colsample 0,8, min_child_weight 5, semilla 42; hasta 600 árboles, parada a los 50.
- **X-d1:** profundidad 1, tasa 0,3; hasta 5.000 árboles, parada a los 200.
- **X-d2:** profundidad 2, tasa 0,1; hasta 3.000 árboles, parada a los 100.
- **M4:** tolerancia 1e-6; 20 % de no ilícitas con peso 5; 3 semillas de submuestreo. Decide la semilla 0; las demás son sensibilidad. Se registra si el optimizador convergió; si no, H1 es no evaluable.
- **O15, O17-d30:** reconstrucción del cuaderno 05, con la codificación ordinal ajustada en el período de ajuste.
- **M1b:** pesos reajustados solo con el período de ajuste, con `fit_data_weights(strict=True)`. Si el optimizador no converge, H4 es no evaluable.

## 8. Resultados descriptivos (sin regla de decisión)

- K*(α) para α = 0,5, 0,2, 0,1 y 0,05, con IC, identificando el modelo usado.
- Curva de riesgo residual.
- Segmentos S1–S4, R1/R2 y L1/L2, con conteos de positivos.
- N24 − N22 y N24-d30 − N22.
- V4.
- Los contrastes de H1–H3 con bloques de 1 y de 7 días.

## 9. Ejecución y registro

- **Código.** El cuaderno `notebooks/07_confirmatoria.ipynb` se construye a partir del código de los cuadernos 03b.1, 05 y 06b, con los cambios que exige este protocolo:
  - cortes de la sección 2;
  - `tag="07"`: caché, modelos y manifiesto propios (`reports/07_manifiesto.json`); no puede sobrescribir nada de junio;
  - IC99 y bootstrap de la sección 3;
  - regla de parada de la sección 4;
  - diseño de H5 de la sección 6.
- **Prueba previa.** Antes de usar los datos reales, se prueba con datos reducidos. La prueba debe recorrer todas las celdas y producir la tabla de decisiones.
- **Registro.** Se anotan semillas, columnas, configuraciones, versiones de paquetes y el commit efectivamente ejecutado. Con los datos reales, el cuaderno se detiene si `src`, el propio cuaderno 07 o `requirements.txt` difieren de la versión etiquetada `protocolo-07`; el único archivo que puede cambiar después de la etiqueta es este protocolo, para registrar el commit.
- **Commit registrado antes de ejecutar:** `2c3a2ba` (etiqueta `protocolo-07`), tras la verificación del código. Esta línea es el único cambio posterior a la etiqueta. La etiqueta no llegó a crearse sobre `046be08`.

## 10. Hallazgo de la auditoría que no se incorpora

**Hallazgo 13: restricción emisor × receptor.** La auditoría sostiene que `interaction_constraints = [TX+SND, TX+RCV]` no impide combinar emisor y receptor en un mismo camino, porque TX está en los dos grupos. Lo comprobamos en XGBoost 3.4.1, que es la versión del proyecto:
- se entrenaron datos simulados donde la interacción S×R es la señal principal, con restricciones `[[TX,S],[TX,R]]` y profundidad 6;
- ninguna de las 1.885 hojas tiene S y R en el mismo camino.

Usar TX amplía lo que se permite en el nodo siguiente; una vez usada S, R queda excluida en ese camino. La interpretación del 03b.1 se mantiene. La comprobación puede repetirse sobre el modelo guardado del 03b.

## 11. Compromisos

1. Se reportan todas las hipótesis, cumplan o no los criterios.
2. No se cambia ningún criterio, configuración ni corte después de ver julio y agosto.
3. Si un error de código impide ejecutar el protocolo tal como está escrito, se corrige solo ese error, se documenta y se reporta.
4. Julio y agosto se usan una sola vez para este protocolo.
5. Si una hipótesis no se reproduce, ese resultado forma parte de la investigación y no motiva otro cambio de protocolo.
