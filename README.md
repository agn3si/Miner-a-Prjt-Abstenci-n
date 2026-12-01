# Predicción y riesgo de abstención electoral por territorio

Proyecto de **Minería de Datos** (Licenciatura en Ciencia de Datos, IIMAS-UNAM) para el **Reto 2 de *Hackea la participación*** del INE: ¿qué secciones electorales podrían tener mayor abstención en la elección intermedia de 2027 y qué tan bien podemos estimarla con su historia y su composición?

**Equipo:** Aldo Sebastián Altamirano Vázquez · Karen Arlet Castrillo Cruz · Adam Edmundo León Navarrete

Se usan los *Conteos Censales de Participación Ciudadana* (CCPC) 2009–2024 a nivel sección electoral. Se trabaja solo con datos agregados, sin información personal. Los resultados son asociaciones, no causas.

---

## Resultados principales

| | Resultado |
|---|---|
| **Tarea 1 · Estimar la abstención** | Lasso sobre el nivel, sin efectos fijos estatales. En el *holdout* 2024 ordena las secciones algo mejor que repetir la abstención de la elección comparable (Spearman 0.838 frente a 0.831, diferencia significativa). En error sin sesgo nacional, la diferencia no es significativa (4.32 frente a 4.41 pp). |
| **Tarea 2 · Riesgo alto** (cuartil superior) | AP 0.82 en 2024. No se distingue de la referencia y tampoco del puntaje de la Tarea 1, así que el semáforo usa un solo modelo. |
| **Tarea 3 · Perfiles** | K-means con k = 4, estable (ARI 0.97). Tiene más estructura que datos permutados, aunque la separación es modesta (silueta 0.20). |
| **Semáforo de prioridad 2027** | 62,600 secciones. No pronostica cuánta abstención habrá: ordena dónde intervenir primero. Rojo (prioridad alta) = el 25% con mayor abstención esperada; amarillo = el siguiente 25%; verde = la mitad restante. El 25% es la regla, no un hallazgo. Revisado hacia atrás, en 2021 el 67% de las secciones que habrían salido en rojo estaban de verdad entre las de mayor abstención (al azar: 25%) y concentraban el 39% de los no votantes reales. Zonas prioritarias: frontera norte y Quintana Roo. |
| **Nivel nacional 2027** | Escenarios de 44.6% a 48.1% de abstención. El error histórico del nivel es de ±3 pp, así que no se da una cifra puntual. |

La historia de cada sección explica casi todo. El modelo aporta mejoras pequeñas, sobre todo en secciones rurales y chicas, y cuantifica su incertidumbre.

---

## Estructura

```
├── src/utils_abstencion.py      módulo compartido: carga, variables, modelos, métricas, inferencia, SHAP
├── notebooks/
│   ├── 01_eda_preprocesamiento        carga, calidad, continuidad de secciones, variables as-of, exploración
│   ├── 02_experimentos_regresion      Tarea 1: referencias → ablación → LazyPredict → Optuna → ensambles → holdout
│   ├── 03_experimentos_clasificacion  Tarea 2: lo mismo con AP y métricas al presupuesto
│   ├── 04_experimentos_perfiles       Tarea 3: 5 algoritmos × k, estabilidad, prueba de permutación
│   ├── 05_modelos_elegidos            reentrenamiento, SHAP, importancia por permutación, errores por segmento
│   └── 06_resultados_despliegue       proyección 2027, intervalos, semáforo, escenarios, CSV entregables
├── entregables_finales_csv/     resultados: proyección por sección, semáforo municipal y distrital, escenarios
├── Reporte_AbstenciónElectoral_CRISP_DM.pdf                  reporte final en formato de artículo (CRISP-DM)
├── requirements.txt
└── datos/                       (no se versiona) CSV del INE, ver "Datos"
```

---

## Datos

Fuente: INE, [Conteos Censales de Participación Ciudadana](https://ine.mx/transparencia/datos-abiertos/visualizacion-datos/conteos-censales-participacion/) (datos abiertos). Descarguen los seis años y descompriman cada uno dentro de `datos/`:

```
datos/
├── DatosAbiertos_DECEyEC_ConteosCensales2009/…/datosabiertos_deceyec_conteoscensales2009_ags.csv  (32 CSV por año)
├── …
└── DatosAbiertos_DECEyEC_ConteosCensales2024/…
```

Si los datos están en otro lugar, definan la variable `ABST_RUTA_DATOS`. Los datos no están en el repositorio porque pesan ~3.5 GB. El notebook 01 verifica que el panel coincida con las cifras del reporte de la versión 1 (406,866 registros sección-elección y 375,954 válidos).

## Instalación y ejecución

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd notebooks
for n in 01 02 03 04 05 06; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 ${n}_*.ipynb
done
```

- **Salidas:** cada notebook guarda lo que lee el siguiente en `artefactos/`. Ninguna elección de modelo está escrita a mano. Los CSV finales quedan en `entregables_finales_csv/`.
- **Colab:** si se copia el repositorio a `MyDrive/Proyecto_Mineria_INE/`, la primera celda de cada notebook monta Drive.
- **Parámetros de la corrida:** 25 ensayos de Optuna por familia, 50 permutaciones de etiquetas, 500 réplicas *bootstrap* y 999 permutaciones pareadas (celda de configuración de 02 y 03).

---

## Metodología (resumen)

- **Abstención** = `NV / (SV + NV)`. Las secciones con `NS` > 20% o con LN < 50 se marcan como no válidas, pero no se borran, para que los rezagos apunten a la elección correcta.
- **Variables *as-of*:**
  - Rezagos de la misma sección: $t-1$ (hace 3 años) y $t-2$ (hace 6 años, mismo tipo de elección), con el salto verificado.
  - Brecha entre ambos rezagos y volatilidad histórica.
  - Composición de la lista nominal de $t-1$.
  - Solo entran variables que existen para todas las elecciones objetivo (2015–2027). Así el modelo validado es exactamente el desplegado.
- **Validación temporal:**
  - Decisiones de variables, modelos e hiperparámetros: folds que validan en 2018 y 2021.
  - 2024 se usa una sola vez al final (*holdout*).
  - Despliegue: se reentrena con todos los años del mismo tipo de elección.
- **Referencias** que el modelo tiene que superar:
  - $y_{t-2}$.
  - $y_{t-2}$ + deriva media.
  - $y_{t-1}$ + brecha entre tipos de elección.
- **Métricas principales:** MAE sin sesgo nacional, Spearman y captura de no votantes en el top 10% (Tarea 1); AP y precisión al presupuesto (Tarea 2).
- **Inferencia:** IC95% por *bootstrap* de municipios, pruebas de permutación pareadas (intercambiando municipios completos) y prueba de permutación de etiquetas.
- **Búsqueda de modelos:** LazyPredict (~36 regresores, ~22 clasificadores) → lista corta → Optuna → ensambles solo si hay modelos buenos y distintos.
- **Semáforo de prioridad:** cortes en P50 y P75 de la proyección 2027 (rojo = el 25% con mayor abstención esperada), igual que los semáforos por cuantiles de otros equipos del reto. Se valida hacia atrás en 2021 y 2024. El nivel nacional se trata aparte, con escenarios explícitos.
- **Intervalos de 80%:** se calibran con los residuos fuera de muestra de las dos intermedias (2021 y 2015) y se elige el ancho más angosto que cubre al menos 80% entre ellas (81% y 90%). No incluyen la incertidumbre del nivel nacional.
- **Escenarios de intervención:** se cruzan efecto (aditivo o proporcional) × presupuesto (secciones o electores), con una verificación retrospectiva en 2021. Los efectos son supuestos: los CCPC no permiten medir el efecto de una campaña.


## Limitaciones

- Solo hay cuatro elecciones modelables (2015–2024). Los IC miden la variación entre secciones dentro de un año, no entre elecciones.
- El nivel nacional de una elección futura no se puede aprender con estos datos.
- No hay escolaridad ni otras variables socioeconómicas. Se probó la concurrencia con elección de gubernatura y no mejora el modelo: el ciclo de gubernaturas coincide casi siempre con el de la elección comparable, y su efecto no se repitió en 2021. Queda pendiente probar variables de secciones vecinas (requieren la cartografía de secciones).
- Cerca de un tercio del error que queda en 2021 es un choque a nivel estado que ninguna variable disponible anticipa.
- Los no votantes esperados se calculan sobre la LN de 2024, que incluye a los `NS`.
