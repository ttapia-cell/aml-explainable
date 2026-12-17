# 03b.1 · Notas de implementación

Cambios respecto al 03b original (commit `9ce563f`), hechos para responder a la tercera auditoría. La validación completa con datos reales se hace en Codespaces.

## 1. Generación de variables

**El cálculo de las 22 variables no cambió.** La función `_compute` de `src/features.py` es idéntica. Prueba: con el código anterior y el actual se calcularon las variables de la misma muestra (283.806 filas); el resultado es idéntico (`DataFrame.equals` = True).

Lo que se añadió:

| Cambio | Archivo | Efecto |
|---|---|---|
| Manifiesto `features.manifest.json` con SHA-256 del Parquet fuente y del código de `features.py` | `src/features.py` | `load_features(df, src=PARQUET)` se detiene si el dataset o el código cambiaron (auditoría H22). Cubre columnas que no están en la llave, como el tipo de pago |
| `build_features` solo recalcula si el manifiesto no coincide | `src/build_features.py` | Ejecutar el cuaderno de nuevo no recalcula variables innecesariamente |

**Tratamiento de la primera transacción de un emisor (sin cambios, ahora documentado):**

| Variable | Valor en la primera transacción |
|---|---|
| `s_days_since_first` | 0 (no es nulo) |
| `s_n_receivers_total` | 0 |
| `s_n_tx_7d`, `s_n_tx_30d` y demás conteos | 0 |
| `s_amt_mean_30d`, `amt_vs_profile` | nulo (no hay transacciones en 30 días para promediar) |

Consecuencias en el cuaderno 03b.1, que son cambios de uso y no de cálculo:
- **B.3b** identifica "sin ninguna transacción previa" con `s_n_receivers_total == 0`. Antes no existía esta tabla. Un primer borrador usaba `s_days_since_first` nulo, que nunca ocurre; se corrigió antes de entregar.
- **M4:**
  - El indicador `sin_historia_30d` se define ahora como `s_n_tx_30d == 0`. Es equivalente al anterior (`s_amt_mean_30d` nulo): en la muestra ambos marcan exactamente las mismas filas (8,6 %).
  - Se añade `sin_historia_previa` (`s_n_receivers_total == 0`). Esto es un cambio de especificación de M4 respecto al 03b.

## 2. Prueba de permutación: equivalencia de la versión optimizada

**Original.** Permutaba las 900 mil etiquetas y recalculaba el AP completo en cada permutación.

**Optimizada.** Sortea solo las posiciones de las ilícitas dentro del orden del puntaje.

**Equivalencia exacta del AP.** El AP depende de las etiquetas solo a través de en qué grupos de empate caen las ilícitas. Si G es el conjunto de grupos con alguna ilícita, c_g el número de ilícitas en el grupo g, TP_g el acumulado de ilícitas hasta g, N_g el número de filas hasta el final de g y P el total de ilícitas:

AP = Σ_{g∈G} (c_g / P) · (TP_g / N_g)

Es la misma fórmula del método `ap()` evaluada solo donde cambia la exhaustividad. Los grupos sin ilícitas aportan cero.

**Equivalencia en distribución:**
- *Global:* permutar todas las etiquetas equivale a elegir uniformemente un subconjunto de P posiciones.
- *Por día:* tanto la versión original como la optimizada eligen uniformemente k_d posiciones entre las filas de cada día.

Las secuencias aleatorias difieren (no se reproducen los mismos valores p dígito a dígito), pero la distribución es la misma.

**Pruebas:**
- `test_nulo_rapido_igual_al_calculo_completo`: para 20 sorteos, el AP rápido coincide con el completo (diferencia < 1e-12).
- `test_nulo_rapido_misma_distribucion_que_el_original`: Kolmogorov-Smirnov entre 400 permutaciones del método original y 400 del rápido, global y por día; no se rechaza igualdad.

## 3. Otras optimizaciones y correcciones

| Cambio | Motivo | Verificación |
|---|---|---|
| `ap_boot`: AP de las 1.000 réplicas bootstrap a la vez | Tiempo | Igual al bucle original (diferencia < 1e-12), también con días de peso cero |
| Caché de orden en `Evaluator`: además de la identidad del arreglo, compara una huella de sus valores | Auditoría H1-A (arreglo modificado en el lugar) | `test_cache_de_orden_no_confunde_arreglos` |
| B.9: el ranking diario se calcula una vez por semilla y no una vez por tipología | **Error de rendimiento:** con 17 tipologías la sección habría tardado horas. No afectaba los resultados | Prueba de integración |

## 4. Desviaciones respecto a lo pedido por la auditoría

| Pedido | Implementado | Razón |
|---|---|---|
| Control negativo con ≥ 20 semillas | Variante A con 20 semillas. Variante B (número fijo de árboles) con **10** | La variante B entrena siempre el número de árboles de la referencia (~300 con datos reales); 10 semillas cuestan unos 30 min. Se declara en el cuaderno |
| Comparador aditivo no lineal (splines/GAM) | XGBoost de profundidad 1 (aditivo no lineal) y familia de restricciones de interacción | Aísla las interacciones sin cambiar representación, observaciones ni algoritmo (acordado con Tamara) |
| M4 con conjunto completo | Submuestreo del 20 % de no ilícitas con 3 semillas; C elegida en mayo; escalamiento ponderado | Memoria; la variación entre semillas se reporta |
| Reconstruir variables con distintas fechas de inicio (H14) | No; B.5 se renombró a "exclusión del período inicial de ajuste" | Fuera del alcance acordado |
| Exclusión de días o semanas (H16) | Tabla de AP y recall por semana ISO | Versión acotada |

## 5. Estado de las pruebas

**Superadas (11/11, `python -m pytest tests`):**
- Variables: solo pasado, transacciones simultáneas, invariancia al futuro, detección de desalineación, fecha faltante.
- AP igual a sklearn y bootstrap igual al bucle.
- Caché de orden: id reutilizado y arreglo modificado en el lugar.
- Curva de capacidad exacta para K entero.
- Caché firmada: reentrena si cambian columnas, etiquetas o parámetros, incluidas las restricciones de interacción.
- Nulo rápido igual al cálculo completo e igual en distribución.

**Integración con datos reducidos** (3 % de una muestra sintética de 9,5 millones de filas con el esquema de SAML-D; 283.806 filas):
- Primera ejecución: 18 celdas, 0 errores, 55 modelos registrados en el manifiesto.
- Segunda ejecución: 29 s, 0 modelos reentrenados. La reanudación funciona.
- El modelo de referencia guardado reproduce sus puntajes.

**Pendientes (solo en Codespaces):**
- Ejecución completa con datos reales.
- Tiempos reales: estimados en 2,5 a 3 h con 4 núcleos.
- Conclusiones del 03b.1.

## 6. Errores y limitaciones conocidos

- **B.3b:** los conteos se muestran con decimales (",0000") porque la tabla pivotada convierte a float cuando falta una combinación. Es solo de formato.
- **Caché anterior:** los resultados del 03b original en `data/processed/03b/` no tienen huella y se reentrenan automáticamente. No hace falta borrarlos.
- **Modelo guardado:** `models/` está excluido de git. El modelo de referencia (`models/03b_ref_completo.json`) queda solo en el codespace. Su huella y la verificación de reproducción quedan en `reports/03b_manifiesto.json`, que sí se sube.
- **M4:** las tablas usan la semilla 0; las otras dos semillas se reportan como AP de junio en la salida de la celda.
- **X-d1 y X-d2** tienen un tope de 3.000 árboles. Si el manifiesto marca `llego_al_tope: true`, el resultado puede estar subestimado.
