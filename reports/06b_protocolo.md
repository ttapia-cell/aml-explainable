# Protocolo del cuaderno 06b · Control corregido por permutación

Registrado el 18 de diciembre de 2026, **antes** de ejecutar el 06b. Este documento se sube al repositorio en un commit propio, anterior al del cuaderno.

## 1. Regla original y resultado que la incumplió

El cuaderno 06 (commit `6753871`) fijó antes de ejecutar esta regla para el control negativo de V4: *todas las semillas con IC95 que incluya 0,5*. El IC95 se obtenía por bootstrap de emisores de evaluación, con el modelo ya entrenado.

| Semilla del control V4 | AUC | IC95 | ¿Incluye 0,5? |
|---|---|---|---|
| 0 | 0,502 | [0,450; 0,553] | Sí |
| 1 | 0,592 | [0,534; 0,639] | No |
| 2 | 0,569 | [0,522; 0,613] | Sí |
| 3 | 0,512 | [0,457; 0,571] | Sí |
| 4 | 0,431 | [0,381; 0,479] | No |

La regla no se cumplió (media de los cinco AUC: 0,521).

El primer control del 06 (V1–V3) también falló: AUC por emisor entre 0,926 y 0,937. Permutaba la etiqueta dentro de estratos de transacciones aportadas por emisor, y esos estratos conservaban la asociación con el grupo. La composición de los estratos se documenta en el 06b.

## 2. Por qué la regla es inadecuada

El IC95 bootstrap mide la variabilidad del AUC **de un modelo ya entrenado** al remuestrear la evaluación. No incluye la variabilidad que produce reentrenar con etiquetas permutadas, que es la que define la distribución bajo la hipótesis nula. Un modelo entrenado con etiquetas al azar puede dar 0,59 o 0,43, y su intervalo condicionado puede excluir 0,5 sin que haya asociación.

Aun con cinco intervalos independientes de cobertura exacta, la probabilidad de que los cinco incluyan 0,5 sería 0,95⁵ = 0,774. Aquí además comparten la muestra de evaluación.

## 3. Protocolo corregido

- **Muestra:** exactamente la de V4 del 06: emparejada por celda (mes × decil de `s_n_tx_30d` × quintil de `s_days_since_first`), una transacción por emisor, misma partición de emisores y mismas semillas de construcción. Antes de permutar, el 06b verifica que reproduce los AUC de V4 (0,954) y V5 (0,795) con una diferencia de 0,005 como máximo. Si no los reproduce, se detiene y no se interpreta.
- **Modelos:**
  - **V5** (22 variables menos `s_n_tx_7d`, `s_n_tx_30d`, `s_amt_sum_30d`, `s_n_receivers_total` y `s_days_since_first`) es el **contraste principal**;
  - **V4** (22 variables) es el complementario.
- **Hipótesis nula:** dentro de cada celda de emparejamiento, la etiqueta A/B es intercambiable entre los emisores de entrenamiento.
- **Esquema de permutación:** en cada réplica, la etiqueta A/B de las filas de entrenamiento se permuta **dentro de su celda**, lo que conserva la proporción de A y B de cada celda. Se reentrena con los mismos hiperparámetros (configuración rápida, 300 árboles) y se evalúa en la misma muestra de junio con las etiquetas reales.
- **Réplicas y semillas:** 100 por modelo, semillas 1000 a 1099. Las mismas permutaciones se aplican a V4 y a V5.
- **Estadístico:** AUC en evaluación. Con una transacción por emisor, el AUC por transacción es el AUC por emisor.
- **Valor p empírico:** p = (1 + número de réplicas con AUC nulo ≥ AUC observado) / 101. Con 100 réplicas, el menor valor posible es 0,0099: no se afirmará p = 0 ni p < 0,001.
- **Diagnóstico del intercambio:** número de celdas con ambas clases, fracción de filas de entrenamiento en esas celdas y fracción media de etiquetas que cambian por réplica. Si menos del 20 % de las etiquetas cambia en promedio, el control se declara insuficientemente aleatorizado y no se interpreta.
- **Criterio de decisión,** para cada modelo:
  1. p < 0,01 (ninguna réplica alcanza el AUC observado), **y**
  2. se mantienen los umbrales originales de relevancia práctica del 06: AUC ≥ 0,70 y límite inferior del IC95 bootstrap > 0,65.

  Los percentiles 95 y 99 del nulo se reportan solo como información descriptiva.
- **Se reporta completo:** media, desviación estándar, percentiles 5, 50, 95 y 99, máximo, número de excedencias y valor p, para V4 y V5.
- Los cinco controles globales del 06 se conservan como antecedente.

## 4. Declaraciones

1. Los AUC observados de V4 (0,954) y V5 (0,795) **ya eran conocidos** cuando se adoptó esta corrección.
2. La corrección responde a un defecto metodológico identificado en una revisión externa (dictamen del 18-dic-2026, veredicto "aceptar con cambios"), no a la búsqueda de un resultado.
3. Los resultados del 06b se reportarán **sean favorables o no**. Si V5 no cumple el criterio, se informará así y no se modificará de nuevo el control.
4. Los resultados del 06b se consideran **exploratorios**. La confirmación requiere aplicar el protocolo congelado a datos reservados (julio y agosto) o a un segundo dataset.

## 5. Alcance de la conclusión posible

Si V5 cumple el criterio, podrá afirmarse que persiste una capacidad discriminatoria considerable entre la actividad legítima de emisores antes de su primera participación ilícita y la de emisores sin participación observada, después del emparejamiento por mes, volumen reciente y antigüedad, y de excluir cinco predictores explícitos de volumen y antigüedad.

No podrá afirmarse:
- que la discriminación sea independiente del volumen y la antigüedad, porque otras variables pueden reflejarlos indirectamente;
- que el generador contenga un artefacto específico;
- nada sobre la capacidad predictiva en sistemas AML reales.

Limitación conocida: el emparejamiento no es exacto. Cuando una celda no tiene suficientes transacciones de B, se conservan todas las de A. En V4 se obtuvieron 6.365 de las 6.705 de B necesarias para la proporción 3:1 en entrenamiento, y 486 de 492 en evaluación. El 06b reporta la cobertura por celda.
