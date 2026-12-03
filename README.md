# Semáforo de abstención 2027: ¿dónde conviene promover el voto primero?

En la elección intermedia de 2021, casi la mitad de las personas en la lista nominal (48%) no fue a votar. En 2027 volverá a haber una intermedia, y los recursos para promover la participación no alcanzan para llegar a todas partes. Este proyecto responde una pregunta muy concreta: **si hubiera que empezar por algún lado, ¿por cuáles secciones electorales conviene empezar?**

La respuesta es un **semáforo interactivo de las 62,600 secciones del país**, construido con la historia de participación de cada una de 2009 a 2024. Lo hicimos para el **Reto 2 de *Hackea la participación*** del INE, como proyecto de **Minería de Datos** (Licenciatura en Ciencia de Datos, IIMAS-UNAM).

**Equipo:** Aldo Sebastián Altamirano Vázquez · Karen Arlet Castrillo Cruz · Adam Edmundo León Navarrete

---

## 🚦 El semáforo

### 👉 [Abrir el semáforo en el navegador](https://agn3si.github.io/Miner-a-Prjt-Abstenci-n/)

No hay que instalar nada. También se puede usar sin conexión: descarga [`semaforo_abstencion_2027.html`](semaforo_abstencion_2027.html) (botón **Download raw file**) y ábrelo con doble clic. Los datos y el mapa vienen dentro del archivo, que pesa unos 14 MB.

### Qué puedes hacer en él

| Pestaña | Para qué sirve |
|---|---|
| **Mapa del semáforo** | Ver el país en rojo, amarillo y verde, y bajar con un clic a cada estado, municipio y sección electoral. Cada nivel muestra su abstención esperada y cuántas personas no votarían; cada sección muestra además su abstención real de 2021, su probabilidad de quedar en rojo, su distrito y su perfil. |
| **Escenarios de campaña** | Simular cuántas personas más votarían con una campaña focalizada. Eliges si la campaña se paga por persona alcanzada (redes, llamadas, contacto directo) o por sección atendida (brigadas, módulos), su tamaño y su efecto, y el tablero te dice qué criterio de selección rinde más. |
| **Rankings** | Las listas de municipios y distritos federales para atender primero, ordenadas por abstención esperada o por número de no votantes, con filtro por tamaño de la lista nominal y por entidad. Un clic en un municipio te lleva a sus secciones en el mapa. |
| **Histórico y modelo** | La abstención nacional por tipo de elección desde 2009, la abstención esperada por entidad y la comparación del modelo contra la referencia, para que cualquiera pueda revisar si el modelo de verdad aporta. |
| **Buscar sección** | Escribes la entidad y el número de sección y ves su ficha completa, su ubicación en un minimapa y las secciones de su mismo municipio con más abstención esperada. |

### Cómo leer los colores

- 🔴 **Rojo, empezar aquí:** el 25% de las secciones con más abstención esperada para 2027.
- 🟡 **Amarillo:** el siguiente 25%.
- 🟢 **Verde:** la otra mitad.

El semáforo **ordena, no pronostica**. Dice dónde actuar primero, no cuánta gente se va a abstener. Que el rojo sea siempre el 25% es una regla de diseño, no un hallazgo. La cifra nacional se trata aparte, con escenarios de **44.6% a 48.1%** de abstención, porque ningún modelo puede adivinar con precisión el nivel de una elección que todavía no ocurre.

### ¿Por qué confiar en él?

Lo pusimos a prueba hacia atrás. Si este mismo semáforo se hubiera armado antes de la intermedia de 2021, sin ver sus resultados:

- **2 de cada 3 secciones en rojo** (67%) habrían estado de verdad entre las de mayor abstención. Eligiendo al azar, la proporción sería de 1 de cada 4.
- Solo el **9%** de las rojas resultaron ser en realidad de baja abstención.
- El rojo habría concentrado el **39% de los no votantes reales**. Un semáforo perfecto, que conociera el resultado de antemano, habría llegado a 42%.

En 2024 la prueba se repite: 74% de acierto en el rojo y 35% de los no votantes reales captados.

### Tres recomendaciones que salen del semáforo

1. **Empezar por el rojo.** Las zonas que más se repiten son la frontera norte y Quintana Roo.
2. **El criterio depende de cómo se paga la campaña.** Si el presupuesto se cuenta en personas alcanzadas, conviene priorizar por la tasa de abstención estimada; ahí el modelo sí hace diferencia. Si se cuenta en secciones atendidas, conviene ir a donde hay más no votantes en números absolutos, y casi da igual qué modelo produzca la estimación.
3. **Una estrategia por perfil.** Las secciones se agrupan en cuatro perfiles, y el semáforo propone un enfoque distinto para cada uno:

| Perfil | Estrategia sugerida |
|---|---|
| Urbano grande y joven | Difusión masiva y digital |
| Urbano maduro | Movilizar el salto entre presidencial e intermedia |
| Pequeño y envejecido | Contacto directo y módulos cercanos |
| Mayormente rural | Prioridad baja: mantener la participación |

---

## Lo que hay detrás

El semáforo sale de tres tareas de minería de datos sobre los *Conteos Censales de Participación Ciudadana* (CCPC) del INE, a nivel sección electoral. Trabajamos solo con datos agregados, sin información personal, y los resultados hablan de asociaciones, no de causas.

| | Resultado |
|---|---|
| **Tarea 1 · Estimar la abstención** | Lasso sobre el nivel, sin efectos fijos estatales. En el *holdout* 2024 ordena las secciones algo mejor que repetir la abstención de la elección comparable (Spearman 0.838 frente a 0.831, diferencia significativa). En error sin sesgo nacional, la diferencia no es significativa (4.32 frente a 4.41 pp). |
| **Tarea 2 · Riesgo alto** (cuartil superior) | AP 0.82 en 2024. No se distingue de la referencia ni del puntaje de la Tarea 1, así que el semáforo usa un solo modelo. |
| **Tarea 3 · Perfiles** | K-means con k = 4, estable (ARI 0.97). Tiene más estructura que datos permutados, aunque la separación es modesta (silueta 0.20). |
| **Nivel nacional 2027** | Escenarios de 44.6% a 48.1% de abstención. El error histórico del nivel es de ±3 pp, así que no damos una cifra puntual. |

La conclusión de fondo es honesta: **la historia de cada sección explica casi todo**. El modelo aporta mejoras pequeñas, sobre todo en secciones rurales y chicas, y lo que más agrega es medir la incertidumbre y probar, con datos reales, que el orden de prioridad funciona.

El reporte completo, en formato de artículo y siguiendo CRISP-DM, está en [`Reporte_AbstenciónElectoral_CRISP_DM.pdf`](Reporte_Abstenci%C3%B3nElectoral_CRISP_DM.pdf).

---

## Estructura del repositorio

```
├── semaforo_abstencion_2027.html   el semáforo interactivo (abrir en el navegador)
├── index.html                      redirige al semáforo cuando se publica con GitHub Pages
├── Reporte_AbstenciónElectoral_CRISP_DM.pdf   reporte final
├── notebooks/
│   ├── 01_eda_preprocesamiento        carga, calidad, continuidad de secciones, variables as-of, exploración
│   ├── 02_experimentos_regresion      Tarea 1: referencias → ablación → LazyPredict → Optuna → ensambles → holdout
│   ├── 03_experimentos_clasificacion  Tarea 2: el mismo recorrido, con AP y métricas al presupuesto
│   ├── 04_experimentos_perfiles       Tarea 3: 5 algoritmos × k, estabilidad, prueba de permutación
│   ├── 05_modelos_elegidos            reentrenamiento, SHAP, importancia por permutación, errores por segmento
│   └── 06_resultados_despliegue       proyección 2027, intervalos, semáforo, escenarios, CSV entregables
├── entregables_finales_csv/        resultados: proyección por sección, semáforo municipal y distrital, escenarios
├── src/utils_abstencion.py         módulo compartido: carga, variables, modelos, métricas, inferencia, SHAP
├── requirements.txt
└── datos/                          (no se versiona) CSV del INE, ver "Datos"
```

---

## Datos

- **Participación:** INE, [Conteos Censales de Participación Ciudadana](https://ine.mx/transparencia/datos-abiertos/visualizacion-datos/conteos-censales-participacion/) 2009–2024 (datos abiertos).
- **Mapa:** cartografía de secciones electorales 2021 del INE, compilada en E. Magar (2019), [*Recent Mexican electoral geography repository*](https://github.com/emagar/mxDistritos) (licencia MIT). Los límites de municipios y estados se arman uniendo esas secciones; los distritos siguen el marco geográfico electoral 2023.

Para reproducir el análisis, descarguen los seis años de los CCPC y descompriman cada uno dentro de `datos/`:

```
datos/
├── DatosAbiertos_DECEyEC_ConteosCensales2009/…/datosabiertos_deceyec_conteoscensales2009_ags.csv  (32 CSV por año)
├── …
└── DatosAbiertos_DECEyEC_ConteosCensales2024/…
```

Si los datos están en otro lugar, definan la variable `ABST_RUTA_DATOS`. No están en el repositorio porque pesan ~3.5 GB. El notebook 01 comprueba que el panel tenga los conteos esperados (406,866 registros sección-elección, de los cuales 375,954 son válidos).

## Instalación y ejecución

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cd notebooks
for n in 01 02 03 04 05 06; do
  jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 ${n}_*.ipynb
done
```

- **Salidas:** cada notebook guarda en `artefactos/` lo que lee el siguiente. Ninguna elección de modelo está escrita a mano. Los CSV finales quedan en `entregables_finales_csv/`, y son los que alimentan el semáforo (si cambian, hay que regenerar el HTML).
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
- No hay escolaridad ni otras variables socioeconómicas. Probamos la concurrencia con elección de gubernatura y no mejora el modelo: el ciclo de gubernaturas coincide casi siempre con el de la elección comparable, y su efecto no se repitió en 2021. Queda pendiente probar variables de secciones vecinas (requieren la cartografía de secciones).
- Cerca de un tercio del error que queda en 2021 es un choque a nivel estado que ninguna variable disponible anticipa.
- Los no votantes esperados se calculan sobre la LN de 2024, que incluye a los `NS`.
