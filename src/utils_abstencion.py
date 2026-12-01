"""
utils_abstencion.py
===================
Módulo compartido del proyecto "Predicción y riesgo de abstención electoral por territorio"
(Reto 2, Hackea la participación – INE). Lo importan los notebooks 01–06.

Contenido
---------
1. Rutas y configuración
2. Carga de los CCPC (CSV estatales -> panel sección-elección)
3. Preparación: banderas de calidad, tasa de abstención, rezagos con verificación de salto
4. Variables "as-of" (todo lo que se conoce ANTES de la elección) y filas futuras (2027)
5. Particiones temporales (folds de desarrollo y holdout)
6. Envoltorios de modelo (regresión del cambio / nivel, clasificación de riesgo, ensambles)
7. Métricas
8. Inferencia: bootstrap por bloques y pruebas de permutación
9. Interpretabilidad: SHAP e importancia por permutación
10. Utilidades de screening (LazyPredict con respaldo manual)

Decisiones de diseño (ver README, sección "Revisión metodológica")
-----------------------------------------------------------------
* No se eliminan filas por calidad: se marca `VALIDO`. Así los rezagos siempre apuntan a la
  elección correcta (t-1 = 3 años, t-2 = 6 años) y la demografía de una sección con mala calidad
  en abstención sigue disponible.
* Todas las variables explicativas son "as-of": se conocen antes de la elección t. La demografía
  y la lista nominal se toman de t-1. Es la única forma de que el modelo validado sea el mismo que
  se despliega en 2027, cuando la lista nominal de 2027 todavía no existe.
* Las filas de 2027 se agregan al panel ANTES de calcular variables, de modo que pasan por el mismo
  código que el entrenamiento.
"""
from __future__ import annotations

import json
import os
import re
import time
import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ==============================================================================
# 1. RUTAS Y CONFIGURACIÓN
# ==============================================================================
ANIOS_ELECCION = [2009, 2012, 2015, 2018, 2021, 2024]
ANIO_PROYECCION = 2027
SEMILLA = 42


def tipo_eleccion(anio: int | np.ndarray) -> np.ndarray:
    """2012, 2018, 2024 -> PRESIDENCIAL; 2009, 2015, 2021, 2027 -> INTERMEDIA."""
    anio = np.asarray(anio)
    return np.where(anio % 6 == 2, "PRESIDENCIAL", "INTERMEDIA")


RUTA_CODIGO = Path(__file__).resolve().parent.parent   # carpeta que contiene src/


def _ruta_datos(raiz: Path) -> Path:
    """Carpeta que contiene las carpetas anuales DatosAbiertos_DECEyEC_ConteosCensales20**.

    Prioridad: variable de entorno ABST_RUTA_DATOS > '<raiz>/datos' (estructura del repositorio) >
    '<raiz>/datos conteos censales[/datos conteos censales]' (como se descomprime la descarga) > '<raiz>' (Drive).
    """
    if os.environ.get("ABST_RUTA_DATOS"):
        return Path(os.environ["ABST_RUTA_DATOS"])
    for cand in [raiz / "datos", raiz / "datos conteos censales" / "datos conteos censales", raiz / "datos conteos censales"]:
        if cand.is_dir() and any(p.name.lower().startswith("datosabiertos_deceyec") for p in cand.iterdir()):
            return cand
    return raiz


def configurar_rutas(ruta_proyecto: str | None = None) -> dict[str, Path]:
    """Devuelve (y crea) las carpetas del proyecto.

    Raíz: argumento > variable de entorno ABST_RUTA_PROYECTO > carpeta del código (local) o Drive (Colab).
    """
    por_omision = "/content/drive/MyDrive/Proyecto_Mineria_INE" if "google.colab" in __import__("sys").modules else RUTA_CODIGO
    raiz = Path(ruta_proyecto or os.environ.get("ABST_RUTA_PROYECTO") or por_omision)
    rutas = {
        "raiz": raiz,
        "datos": _ruta_datos(raiz),
        "checkpoints": raiz / "checkpoints_parquet",
        "artefactos": raiz / "artefactos",
        "modelos": raiz / "artefactos" / "modelos",
        "figuras": raiz / "artefactos" / "figuras",
        "entregables": raiz / "entregables_finales_csv",
    }
    for k, p in rutas.items():
        if k not in ("raiz", "datos"):
            p.mkdir(parents=True, exist_ok=True)
    return rutas


def ruta_relativa(ruta, raiz) -> str:
    """Ruta para imprimir sin exponer la carpeta local: '<proyecto>/...' si está dentro del proyecto."""
    try:
        return "<proyecto>/" + Path(ruta).resolve().relative_to(Path(raiz).resolve()).as_posix()
    except ValueError:
        return str(ruta)


def guardar_json(obj, ruta: str | Path) -> None:
    def _conv(o):
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        raise TypeError(type(o))

    Path(ruta).write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=_conv), encoding="utf-8")


def leer_json(ruta: str | Path):
    return json.loads(Path(ruta).read_text(encoding="utf-8"))


# ==============================================================================
# 2. CARGA DE LOS CCPC
# ==============================================================================
MAPEO_COLUMNAS = {
    "ANIO": "AELEC", "AÑO": "AELEC", "ANO": "AELEC",
    "CVE_EDO": "EDOCVE", "ID_ESTADO": "EDOCVE", "ESTADO": "EDOCVE",
    "NOM_EDO": "EDONOM", "NOMBRE_ESTADO": "EDONOM",
    "CVE_MPIO": "MPIOCVE", "ID_MUNICIPIO": "MPIOCVE", "MUNICIPIO": "MPIOCVE",
    "NOM_MPIO": "MPIONOM", "NOMBRE_MUNICIPIO": "MPIONOM",
    "TIPO_SECCION": "TIPOSEC", "TIPO": "TIPOSEC",
}

CATALOGO_ENTIDADES = {
    1: "Aguascalientes", 2: "Baja California", 3: "Baja California Sur", 4: "Campeche",
    5: "Coahuila", 6: "Colima", 7: "Chiapas", 8: "Chihuahua", 9: "Ciudad de México",
    10: "Durango", 11: "Guanajuato", 12: "Guerrero", 13: "Hidalgo", 14: "Jalisco",
    15: "Estado de México", 16: "Michoacán", 17: "Morelos", 18: "Nayarit", 19: "Nuevo León",
    20: "Oaxaca", 21: "Puebla", 22: "Querétaro", 23: "Quintana Roo", 24: "San Luis Potosí",
    25: "Sinaloa", 26: "Sonora", 27: "Tabasco", 28: "Tamaulipas", 29: "Tlaxcala",
    30: "Veracruz", 31: "Yucatán", 32: "Zacatecas",
}


def procesar_archivo_estatal(ruta_csv: str | Path, anio_carpeta: int | None = None,
                             umbral_ln_pequena: int = 50) -> tuple[pd.DataFrame, dict]:
    """Lee un CSV estatal (una fila por sección × sexo × edad) y lo agrega a nivel sección.

    Cambios respecto a la versión original:
    * SEXO y EDAD faltantes ya no se convierten en 0 (antes SEXO faltante contaba como hombre y
      EDAD faltante bajaba la edad promedio). Se registran en la bitácora.
    * La edad promedio se calcula solo sobre la LN con edad conocida.
    """
    ruta_csv = Path(ruta_csv)
    df = None
    # utf-8-sig primero: los CSV de 2024 traen BOM; con 'utf-8' la primera columna se leía como '﻿AELEC'
    for enc in ["utf-8-sig", "latin-1", "cp1252"]:
        try:
            df = pd.read_csv(ruta_csv, encoding=enc, low_memory=False)
            break
        except UnicodeDecodeError:
            continue
    if df is None:
        raise ValueError(f"No se pudo leer {ruta_csv}")

    df.columns = (df.columns.str.replace("﻿", "", regex=False).str.strip().str.upper()
                  .str.translate(str.maketrans("ÁÉÍÓÚÑ", "AEIOUN")))
    df = df.rename(columns={k.translate(str.maketrans("ÁÉÍÓÚÑ", "AEIOUN")): v
                            for k, v in MAPEO_COLUMNAS.items()})
    if "AELEC" not in df.columns and anio_carpeta is not None:
        df["AELEC"] = anio_carpeta

    # Claves: una fila sin entidad o sin sección no se puede asignar (antes se convertía en la sección 0)
    for col in ["EDOCVE", "SECCION", "AELEC"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if anio_carpeta is not None:
        df["AELEC"] = df["AELEC"].fillna(anio_carpeta)
    sin_clave = df["EDOCVE"].isna() | df["SECCION"].isna()
    filas_sin_clave = int(sin_clave.sum())
    df = df.loc[~sin_clave].copy()
    for col in ["EDOCVE", "SECCION", "AELEC"]:
        df[col] = df[col].astype("int32")
    for col in ["LN", "SV", "NV", "NS"]:  # conteos: faltante = 0 registros
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype("int32")
    for col in ["SEXO", "EDAD"]:  # nullable: faltante != 0
        df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["MPIOCVE", "DEF", "DEL"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int32")
    for col in ["EDONOM", "MPIONOM", "TIPOSEC"]:
        if col in df.columns:
            df[col] = df[col].fillna("SIN_DATO").astype(str).str.strip()

    inconsistencias_ln = int((df["LN"] != (df["SV"] + df["NV"] + df["NS"])).sum())
    edades_atipicas = int((df["EDAD"] > 100).sum())
    ln_sexo_faltante = int(df.loc[df["SEXO"].isna(), "LN"].sum())
    ln_edad_faltante = int(df.loc[df["EDAD"].isna(), "LN"].sum())
    ln_total_archivo = int(df["LN"].sum())
    ns_total_archivo = int(df["NS"].sum())

    edad_ok = df["EDAD"].notna()
    df["LN_MUJERES"] = np.where(df["SEXO"] == 1, df["LN"], 0)
    df["LN_SEXO_CONOCIDO"] = np.where(df["SEXO"].notna(), df["LN"], 0)
    df["LN_JOVENES_18_29"] = np.where(df["EDAD"].between(18, 29), df["LN"], 0)
    df["LN_ADULTOS_30_59"] = np.where(df["EDAD"].between(30, 59), df["LN"], 0)
    df["LN_MAYORES_60_MAS"] = np.where(df["EDAD"] >= 60, df["LN"], 0)
    df["LN_EDAD_CONOCIDA"] = np.where(edad_ok, df["LN"], 0)
    df["SUMA_EDAD_PONDERADA"] = np.where(edad_ok, df["EDAD"].clip(upper=100) * df["LN"], 0)

    cols_id = ["AELEC", "EDOCVE", "SECCION"]
    cols_contexto = [c for c in ["EDONOM", "MPIOCVE", "MPIONOM", "TIPOSEC", "DEF", "DEL"] if c in df.columns]
    cols_suma = ["LN", "SV", "NV", "NS", "LN_MUJERES", "LN_SEXO_CONOCIDO", "LN_JOVENES_18_29",
                 "LN_ADULTOS_30_59", "LN_MAYORES_60_MAS", "LN_EDAD_CONOCIDA", "SUMA_EDAD_PONDERADA"]
    agg = {c: "first" for c in cols_contexto}
    agg.update({c: "sum" for c in cols_suma})
    sec = df.groupby(cols_id, as_index=False).agg(agg)

    ln = sec["LN"].replace(0, np.nan)
    ln_edad = sec["LN_EDAD_CONOCIDA"].replace(0, np.nan)
    ln_sexo = sec["LN_SEXO_CONOCIDO"].replace(0, np.nan)
    sec["PROP_MUJERES"] = (sec["LN_MUJERES"] / ln_sexo).astype("float32")
    sec["PROP_JOVENES_18_29"] = (sec["LN_JOVENES_18_29"] / ln_edad).astype("float32")
    sec["PROP_ADULTOS_30_59"] = (sec["LN_ADULTOS_30_59"] / ln_edad).astype("float32")
    sec["PROP_MAYORES_60_MAS"] = (sec["LN_MAYORES_60_MAS"] / ln_edad).astype("float32")
    sec["EDAD_PROMEDIO_SEC"] = (sec["SUMA_EDAD_PONDERADA"] / ln_edad).astype("float32")
    sec["TASA_PARTICIPACION"] = (sec["SV"] / ln * 100).astype("float32")
    sec["TASA_ABSTENCION_NV"] = (sec["NV"] / ln * 100).astype("float32")
    sec["TASA_NO_ESPECIFICADO"] = (sec["NS"] / ln * 100).astype("float32")
    sec["TIPO_ELECCION"] = tipo_eleccion(sec["AELEC"])
    sec = sec.drop(columns=[c for c in cols_suma if c.startswith(("LN_", "SUMA_"))])

    audit = {
        "anio_carpeta": anio_carpeta, "archivo": ruta_csv.name,
        "aelec": int(sec["AELEC"].iloc[0]) if len(sec) else anio_carpeta,
        "edocve": int(sec["EDOCVE"].iloc[0]) if len(sec) else None,
        "filas_crudas": len(df) + filas_sin_clave, "filas_sin_clave": filas_sin_clave, "secciones_unicas": len(sec),
        "filas_inconsistentes_ln": inconsistencias_ln,
        "registros_edad_mayor_100": edades_atipicas,
        "ln_sexo_faltante": ln_sexo_faltante, "ln_edad_faltante": ln_edad_faltante,
        "secciones_ln_menor_umbral": int((sec["LN"] < umbral_ln_pequena).sum()),
        "secciones_100pct_ns": int(((sec["NS"] == sec["LN"]) & (sec["LN"] > 0)).sum()),
        "pct_ns_estatal": round(ns_total_archivo / ln_total_archivo * 100, 4) if ln_total_archivo else 0.0,
    }
    return sec, audit


def explorar_carpetas_anuales(ruta_raiz: str | Path,
                              prefijo: str = "DatosAbiertos_DECEyEC_ConteosCensales20") -> dict[int, list[Path]]:
    raiz = Path(ruta_raiz)
    if not raiz.exists():
        raise FileNotFoundError(f"No existe la ruta: {raiz}")
    mapa, inventario = {}, []
    carpetas = sorted(c for c in raiz.iterdir() if c.is_dir() and c.name.lower().startswith(prefijo.lower()))
    if not carpetas:
        raise FileNotFoundError(f"No hay carpetas '{prefijo}*' en {raiz}. Definan ABST_RUTA_DATOS.")
    for carpeta in carpetas:
        m = re.search(r"(20\d{2})", carpeta.name)
        if not m:
            continue
        anio = int(m.group(1))
        csvs = sorted(p for p in carpeta.rglob("*") if p.is_file() and p.suffix.lower() == ".csv"
                      and not any(w in p.name.lower() for w in ["diccionario", "catalogo", "leeme", "readme"]))
        mapa[anio] = csvs
        inventario.append({"Año": anio, "Carpeta": carpeta.name, "CSVs": len(csvs),
                           "Estatus": "Completo (32)" if len(csvs) == 32 else f"Incompleto ({len(csvs)}/32)"})
    return mapa, pd.DataFrame(inventario)


def _a_parquet_seguro(df: pd.DataFrame) -> pd.DataFrame:
    """Evita ArrowTypeError (en el original este bloque quedó después del return y nunca corría)."""
    df = df.copy()
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype("string")
    return df


def consolidar_carpeta_anual(anio: int, archivos: list[Path], carpeta_checkpoints: Path | None = None,
                             forzar_recalculo: bool = False) -> tuple[pd.DataFrame, pd.DataFrame]:
    if carpeta_checkpoints is not None:
        carpeta_checkpoints = Path(carpeta_checkpoints)
        carpeta_checkpoints.mkdir(parents=True, exist_ok=True)
        p_sec = carpeta_checkpoints / f"panel_secciones_{anio}.parquet"
        p_bit = carpeta_checkpoints / f"bitacora_calidad_{anio}.parquet"
        if not forzar_recalculo and p_sec.exists() and p_bit.exists():
            print(f"[{anio}] checkpoint {p_sec.name}")
            return pd.read_parquet(p_sec), pd.read_parquet(p_bit)
    print(f"[{anio}] procesando {len(archivos)} archivos…")
    dfs, bits = [], []
    for ruta in archivos:
        try:
            d, a = procesar_archivo_estatal(ruta, anio_carpeta=anio)
            dfs.append(d)
            bits.append(a)
        except Exception as e:  # noqa: BLE001
            print(f"  [!] {ruta.name}: {e}")
    df_anio = pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame()
    df_bit = pd.DataFrame(bits)
    if carpeta_checkpoints is not None and not df_anio.empty:
        _a_parquet_seguro(df_anio).to_parquet(p_sec, index=False)
        _a_parquet_seguro(df_bit).to_parquet(p_bit, index=False)
    return df_anio, df_bit


def construir_panel(ruta_datos: str | Path, anios: list[int] | None = None,
                    carpeta_checkpoints: Path | None = None, forzar_recalculo: bool = False):
    mapa, inventario = explorar_carpetas_anuales(ruta_datos)
    if anios is not None:
        mapa = {a: r for a, r in mapa.items() if a in anios}
    dfs, bits = [], []
    for anio, rutas in sorted(mapa.items()):
        if rutas:
            d, b = consolidar_carpeta_anual(anio, rutas, carpeta_checkpoints, forzar_recalculo)
            dfs.append(d)
            bits.append(b)
    panel = pd.concat(dfs, ignore_index=True)
    bit = pd.concat(bits, ignore_index=True)
    for c in ["EDONOM", "MPIONOM", "TIPOSEC", "TIPO_ELECCION"]:
        if c in panel.columns:
            panel[c] = panel[c].astype(str)
    panel["EDONOM"] = panel["EDOCVE"].map(CATALOGO_ENTIDADES).fillna(panel["EDONOM"])
    return panel, bit, inventario


# ==============================================================================
# 3. PREPARACIÓN
# ==============================================================================
COLS_DEMOGRAFICAS = ["LN", "PROP_MUJERES", "PROP_JOVENES_18_29", "PROP_ADULTOS_30_59",
                     "PROP_MAYORES_60_MAS", "EDAD_PROMEDIO_SEC"]


def preparar_panel(panel: pd.DataFrame, max_pct_ns: float = 20.0, min_ln: int = 50):
    """Marca calidad y calcula la tasa de abstención efectiva. NO elimina filas.

    Devuelve (panel_preparado, bitacora_limpieza). Una fila con VALIDO=False conserva su demografía,
    pero su TASA_ABSTENCION es NaN (no se usa como objetivo ni como rezago).
    """
    df = panel.copy()
    n0 = len(df)
    ok_ns = df["TASA_NO_ESPECIFICADO"] <= max_pct_ns
    ok_ln = df["LN"] >= min_ln
    ok_cnt = (df["SV"] + df["NV"]) > 0
    df["VALIDO"] = ok_ns & ok_ln & ok_cnt
    bit = pd.DataFrame([
        {"Etapa": "1. Panel original", "Secciones_Eleccion": n0, "Excluidas_Paso": 0},
        {"Etapa": f"2. NS <= {max_pct_ns}%", "Secciones_Eleccion": int(ok_ns.sum()), "Excluidas_Paso": int((~ok_ns).sum())},
        {"Etapa": f"3. LN >= {min_ln}", "Secciones_Eleccion": int((ok_ns & ok_ln).sum()), "Excluidas_Paso": int((ok_ns & ~ok_ln).sum())},
        {"Etapa": "4. SV+NV > 0", "Secciones_Eleccion": int(df["VALIDO"].sum()), "Excluidas_Paso": int((ok_ns & ok_ln & ~ok_cnt).sum())},
    ])
    bit["Pct_Conservado"] = (bit["Secciones_Eleccion"] / n0 * 100).round(2)
    conocidos = (df["SV"] + df["NV"]).replace(0, np.nan)
    df["TASA_ABSTENCION"] = np.where(df["VALIDO"], df["NV"] / conocidos * 100, np.nan).astype("float32")
    df["TIPO_ELECCION"] = tipo_eleccion(df["AELEC"])
    return df, bit


def agregar_filas_futuras(df: pd.DataFrame, anio: int = ANIO_PROYECCION, anio_base: int = 2024) -> pd.DataFrame:
    """Agrega filas vacías para `anio` (una por sección presente en `anio_base`).

    Solo copian identificadores territoriales y TIPOSEC; todo lo demás queda NaN y se rellena con las
    MISMAS funciones de rezago que se usan en entrenamiento.
    """
    claves = ["EDOCVE", "EDONOM", "MPIOCVE", "MPIONOM", "DEF", "DEL", "SECCION", "TIPOSEC"]
    claves = [c for c in claves if c in df.columns]
    fut = df.loc[df["AELEC"] == anio_base, claves].drop_duplicates(["EDOCVE", "SECCION"]).copy()
    fut["AELEC"] = anio
    fut["TIPO_ELECCION"] = tipo_eleccion(anio).item()
    fut["VALIDO"] = False
    fut["ES_FUTURO"] = True
    out = pd.concat([df.assign(ES_FUTURO=False), fut], ignore_index=True)
    return out


def _rezago(df: pd.DataFrame, col: str, k: int, salto_anios: int) -> pd.Series:
    """Valor de `col` k elecciones atrás en la misma sección, solo si el salto es exacto."""
    g = df.groupby(["EDOCVE", "SECCION"], sort=False)
    val = g[col].shift(k)
    anio_prev = g["AELEC"].shift(k)
    return val.where((df["AELEC"] - anio_prev) == salto_anios)


def construir_variables(df: pd.DataFrame) -> pd.DataFrame:
    """Rezagos y variables as-of. Requiere que `df` venga de preparar_panel (+ agregar_filas_futuras).

    Notación: y_t = TASA_ABSTENCION de la elección t; t-1 = hace 3 años (otro régimen);
    t-2 = hace 6 años (mismo régimen).
    """
    df = df.sort_values(["EDOCVE", "SECCION", "AELEC"]).reset_index(drop=True)
    y = "TASA_ABSTENCION"
    # --- Rezagos de abstención (con verificación de salto: corrige el bug de ABST_LAG_INMEDIATO)
    df["ABST_LAG_INMEDIATO"] = _rezago(df, y, 1, 3)       # y_{t-1}
    df["ABST_LAG_COMPARABLE"] = _rezago(df, y, 2, 6)      # y_{t-2}
    df["ABST_LAG_T3"] = _rezago(df, y, 3, 9)              # y_{t-3}
    df["ABST_LAG_T4"] = _rezago(df, y, 4, 12)             # y_{t-4}
    # --- Objetivo del enfoque de cambio
    df["DELTA_ABST_COMPARABLE"] = df[y] - df["ABST_LAG_COMPARABLE"]
    # --- Variables dinámicas
    df["BRECHA_T1_T2"] = df["ABST_LAG_INMEDIATO"] - df["ABST_LAG_COMPARABLE"]
    df["DELTA_RECIENTE_SEC"] = df["ABST_LAG_INMEDIATO"] - df["ABST_LAG_T3"]          # cambio del otro régimen
    df["TENDENCIA_COMPARABLE"] = df["ABST_LAG_COMPARABLE"] - df["ABST_LAG_T4"]       # cambio previo del mismo régimen
    # Percentil del rezago comparable dentro de la elección (posición relativa, inmune al nivel nacional)
    df["ABST_LAG_COMPARABLE_PCTL"] = df.groupby("AELEC")["ABST_LAG_COMPARABLE"].rank(pct=True)
    # Volatilidad histórica causal: desviación estándar de la abstención centrada por año, con datos < t
    media_anio = df.groupby("AELEC")[y].transform("mean")
    x_prev = (df[y] - media_anio).groupby([df["EDOCVE"], df["SECCION"]], sort=False).shift(1)
    grp = [df["EDOCVE"], df["SECCION"]]
    n_obs = x_prev.notna().astype("int32").groupby(grp, sort=False).cumsum()
    s1 = x_prev.fillna(0.0).groupby(grp, sort=False).cumsum()
    s2 = (x_prev.fillna(0.0) ** 2).groupby(grp, sort=False).cumsum()
    with np.errstate(divide="ignore", invalid="ignore"):
        var = np.where(n_obs >= 2, (s2 - s1 ** 2 / n_obs) / (n_obs - 1), np.nan)
    df["VOLATILIDAD_HIST_SEC"] = np.sqrt(np.maximum(var, 0.0)).astype("float32")
    # --- Demografía as-of (t-1) y crecimiento de la LN entre t-2 y t-1 (3 años en entrenamiento y en 2027)
    for c in COLS_DEMOGRAFICAS:
        df[f"{c}_PREV"] = _rezago(df, c, 1, 3)
    ln_t2 = _rezago(df, "LN", 2, 6)
    df["LN_PREV_LOG"] = np.log1p(df["LN_PREV"])
    df["CREC_LN_PREV_PCT"] = (df["LN_PREV"] - ln_t2) / ln_t2.replace(0, np.nan) * 100
    # --- Promedios regionales de la brecha t-1 vs t-2 (candidatos a sobreajuste: se evalúan en ablación).
    # Antes se promediaba DELTA_RECIENTE_SEC, que no existe en 2015 (requiere 2006): en los folds que entrenan
    # con 2015 la variable desaparecía y en el despliegue reaparecía. BRECHA_T1_T2 existe para 2015–2027.
    df["BRECHA_T1_T2_MPIO"] = df.groupby(["AELEC", "EDOCVE", "MPIOCVE"])["BRECHA_T1_T2"].transform("mean")
    df["BRECHA_T1_T2_EDO"] = df.groupby(["AELEC", "EDOCVE"])["BRECHA_T1_T2"].transform("mean")
    # Ancla de la referencia t-1: brecha entre regímenes observada la vez anterior (y_{t-2} - y_{t-3}); as-of.
    df["BRECHA_T2_T3"] = df["ABST_LAG_COMPARABLE"] - df["ABST_LAG_T3"]
    # --- Categóricas como texto
    for c in ["TIPOSEC", "TIPO_ELECCION"]:
        df[c] = df[c].astype(str)
    df["EDOCVE_CAT"] = df["EDOCVE"].astype(int).astype(str).str.zfill(2)
    # Bloque para inferencia (municipio): las secciones de un mismo municipio no son independientes
    df["BLOQUE_MPIO"] = df["EDOCVE"].astype(int).astype(str) + "_" + df["MPIOCVE"].astype("Int64").astype(str)
    return df


def panel_modelable(df: pd.DataFrame) -> pd.DataFrame:
    """Filas con objetivo observado y rezago comparable (2015, 2018, 2021, 2024)."""
    m = df["VALIDO"] & df["TASA_ABSTENCION"].notna() & df["ABST_LAG_COMPARABLE"].notna()
    return df.loc[m].copy()


# ==============================================================================
# 4. CONJUNTOS DE VARIABLES
# ==============================================================================
# Conjunto NÚCLEO: solo variables que existen para todas las elecciones objetivo (2015, 2018, 2021, 2024 y
# 2027). Así el modelo de cada fold, el del holdout y el desplegado usan exactamente las mismas columnas.
# DELTA_RECIENTE_SEC (y_{t-1}-y_{t-3}, falta en 2015) y TENDENCIA_COMPARABLE (y_{t-2}-y_{t-4}, falta en
# 2015 y 2018) se siguen calculando como descriptivas, pero NO entran al modelo: su indicador de faltante
# era, de hecho, una variable ficticia de año.
FEATS_HISTORIA = ["ABST_LAG_COMPARABLE", "ABST_LAG_INMEDIATO", "BRECHA_T1_T2", "VOLATILIDAD_HIST_SEC",
                  "ABST_LAG_COMPARABLE_PCTL"]
FEATS_DEMOGRAFIA = ["LN_PREV_LOG", "CREC_LN_PREV_PCT", "PROP_MUJERES_PREV", "PROP_JOVENES_18_29_PREV",
                    "PROP_MAYORES_60_MAS_PREV", "EDAD_PROMEDIO_SEC_PREV"]
# PROP_ADULTOS_30_59 se omite: jóvenes + adultos + mayores = 1 (colinealidad exacta)
FEATS_REGIONALES = ["BRECHA_T1_T2_MPIO", "BRECHA_T1_T2_EDO"]
FEATS_DESCRIPTIVAS = ["DELTA_RECIENTE_SEC", "TENDENCIA_COMPARABLE"]   # no entran al modelo (ver arriba)


@dataclass
class ConfigVariables:
    """Qué entra al modelo. Se elige en los folds de desarrollo (notebook 02/03), no en 2024."""
    objetivo: str = "delta"          # 'delta' (y_t - y_{t-2}) o 'nivel' (y_t)
    usar_edocve: bool = False        # dummies de entidad
    usar_regionales: bool = False    # promedios municipal/estatal del cambio reciente
    regimen: str = "todos"           # 'todos' (con TIPO_ELECCION) o 'mismo' (solo mismo tipo de elección)

    def num(self) -> list[str]:
        cols = FEATS_HISTORIA + FEATS_DEMOGRAFIA
        if self.usar_regionales:
            cols = cols + FEATS_REGIONALES
        return cols

    def cat(self) -> list[str]:
        cols = ["TIPOSEC"]
        if self.usar_edocve:
            cols.append("EDOCVE_CAT")
        if self.regimen == "todos":
            cols.append("TIPO_ELECCION")
        return cols

    def to_dict(self):
        return dict(objetivo=self.objetivo, usar_edocve=self.usar_edocve,
                    usar_regionales=self.usar_regionales, regimen=self.regimen)

    @classmethod
    def from_dict(cls, d):
        return cls(**d)

    def etiqueta(self):
        return (f"{self.objetivo}|edo={'sí' if self.usar_edocve else 'no'}|"
                f"reg={'sí' if self.usar_regionales else 'no'}|{self.regimen}")


# ==============================================================================
# 5. PARTICIONES TEMPORALES
# ==============================================================================
# Elecciones con rezago comparable: 2015, 2018, 2021, 2024.
#   Desarrollo (elegir variables, modelos e hiperparámetros): validar en 2018 y en 2021.
#   Holdout (se mira UNA vez, al final): 2024.
ANIOS_VAL_DEV = [2018, 2021]
ANIO_HOLDOUT = 2024


def anios_entrenamiento(anio_val: int, regimen: str, anios_disp=(2015, 2018, 2021, 2024)) -> list[int]:
    previos = [a for a in anios_disp if a < anio_val]
    if regimen == "mismo":
        previos = [a for a in previos if tipo_eleccion(a) == tipo_eleccion(anio_val)]
    return previos


def folds_desarrollo(regimen: str) -> list[tuple[list[int], int]]:
    out = []
    for v in ANIOS_VAL_DEV:
        tr = anios_entrenamiento(v, regimen)
        if tr:
            out.append((tr, v))
    return out


def fold_holdout(regimen: str) -> tuple[list[int], int]:
    return anios_entrenamiento(ANIO_HOLDOUT, regimen), ANIO_HOLDOUT


def anios_despliegue(regimen: str, anio=ANIO_PROYECCION) -> list[int]:
    return anios_entrenamiento(anio, regimen)


# ==============================================================================
# 6. ESTIMADORES Y ENVOLTORIOS
# ==============================================================================
FAMILIAS_REG = {  # familia -> grupo (para diversidad de ensambles)
    "ridge": "lineal", "lasso": "lineal", "elasticnet": "lineal", "huber": "lineal_robusto",
    "linearsvr": "lineal_robusto", "hgb": "boosting", "lgbm": "boosting", "xgb": "boosting",
    "rf": "bagging", "et": "bagging", "knn": "vecinos", "mlp": "red",
}
FAMILIAS_CLF = {
    "logreg": "lineal", "ridgeclf": "lineal", "hgb": "boosting", "lgbm": "boosting", "xgb": "boosting",
    "rf": "bagging", "et": "bagging", "knn": "vecinos", "mlp": "red", "nb": "probabilistico", "lda": "lineal",
}
# Mapeo de nombres de LazyPredict -> familia afinable
LAZY_A_FAMILIA_REG = {
    "Ridge": "ridge", "RidgeCV": "ridge", "BayesianRidge": "ridge", "LinearRegression": "ridge",
    "TransformedTargetRegressor": "ridge", "Lars": "ridge", "LarsCV": "ridge", "SGDRegressor": "ridge",
    "Lasso": "lasso", "LassoCV": "lasso", "LassoLars": "lasso", "LassoLarsCV": "lasso", "LassoLarsIC": "lasso",
    "OrthogonalMatchingPursuit": "lasso", "OrthogonalMatchingPursuitCV": "lasso",
    "ElasticNet": "elasticnet", "ElasticNetCV": "elasticnet", "HuberRegressor": "huber",
    "LinearSVR": "linearsvr", "PassiveAggressiveRegressor": "linearsvr", "RANSACRegressor": "huber",
    "TweedieRegressor": "ridge", "HistGradientBoostingRegressor": "hgb", "GradientBoostingRegressor": "hgb",
    "AdaBoostRegressor": "hgb", "LGBMRegressor": "lgbm", "XGBRegressor": "xgb",
    "RandomForestRegressor": "rf", "BaggingRegressor": "rf", "DecisionTreeRegressor": "rf",
    "ExtraTreesRegressor": "et", "ExtraTreeRegressor": "et", "KNeighborsRegressor": "knn",
    "MLPRegressor": "mlp",
}
LAZY_A_FAMILIA_CLF = {
    "LogisticRegression": "logreg", "SGDClassifier": "logreg", "LinearSVC": "logreg",
    "CalibratedClassifierCV": "logreg", "PassiveAggressiveClassifier": "logreg", "Perceptron": "logreg",
    "RidgeClassifier": "ridgeclf", "RidgeClassifierCV": "ridgeclf",
    "LinearDiscriminantAnalysis": "lda", "QuadraticDiscriminantAnalysis": "lda",
    "HistGradientBoostingClassifier": "hgb", "AdaBoostClassifier": "hgb", "LGBMClassifier": "lgbm",
    "XGBClassifier": "xgb", "RandomForestClassifier": "rf", "BaggingClassifier": "rf",
    "DecisionTreeClassifier": "rf", "ExtraTreesClassifier": "et", "ExtraTreeClassifier": "et",
    "KNeighborsClassifier": "knn", "MLPClassifier": "mlp", "GaussianNB": "nb", "BernoulliNB": "nb",
    "NearestCentroid": "lda",
}
# Modelos que no escalan a ~50-170 mil filas (memoria O(n^2) o tiempo O(n^2-n^3))
LAZY_EXCLUIR = {"KernelRidge", "GaussianProcessRegressor", "SVR", "NuSVR", "QuantileRegressor",
                "SVC", "NuSVC", "LabelPropagation", "LabelSpreading", "GaussianProcessClassifier",
                "StackingClassifier", "StackingRegressor", "SelfTrainingClassifier", "CategoricalNB",
                "TunedThresholdClassifierCV", "FixedThresholdClassifier", "TheilSenRegressor"}


def crear_estimador(familia: str, params: dict | None = None, tarea: str = "reg"):
    """Construye el estimador de una familia con sus hiperparámetros."""
    p = dict(params or {})
    if tarea == "reg":
        from sklearn import ensemble, linear_model, neighbors, neural_network, svm
        if familia == "ridge":
            return linear_model.Ridge(**{"alpha": 1.0, **p})
        if familia == "lasso":
            return linear_model.Lasso(**{"alpha": 0.01, "max_iter": 5000, **p})
        if familia == "elasticnet":
            return linear_model.ElasticNet(**{"alpha": 0.01, "l1_ratio": 0.5, "max_iter": 5000, **p})
        if familia == "huber":
            return linear_model.HuberRegressor(**{"max_iter": 500, **p})
        if familia == "linearsvr":
            return svm.LinearSVR(**{"max_iter": 5000, "random_state": SEMILLA, **p})
        if familia == "hgb":
            return ensemble.HistGradientBoostingRegressor(**{"random_state": SEMILLA, **p})
        if familia == "rf":
            return ensemble.RandomForestRegressor(**{"n_estimators": 200, "min_samples_leaf": 20, "n_jobs": -1, "random_state": SEMILLA, **p})
        if familia == "et":
            return ensemble.ExtraTreesRegressor(**{"n_estimators": 200, "min_samples_leaf": 20, "n_jobs": -1, "random_state": SEMILLA, **p})
        if familia == "knn":
            return neighbors.KNeighborsRegressor(**{"n_neighbors": 50, "n_jobs": -1, **p})
        if familia == "mlp":
            return neural_network.MLPRegressor(**{"hidden_layer_sizes": (64, 32), "early_stopping": True, "max_iter": 300, "random_state": SEMILLA, **p})
        if familia == "lgbm":
            import lightgbm as lgb
            return lgb.LGBMRegressor(**{"n_estimators": 400, "learning_rate": 0.05, "verbose": -1, "random_state": SEMILLA, **p})
        if familia == "xgb":
            import xgboost as xgb
            return xgb.XGBRegressor(**{"n_estimators": 400, "learning_rate": 0.05, "tree_method": "hist", "random_state": SEMILLA, "n_jobs": -1, **p})
    else:
        from sklearn import discriminant_analysis, ensemble, linear_model, naive_bayes, neighbors, neural_network
        from sklearn.calibration import CalibratedClassifierCV
        if familia == "logreg":
            return linear_model.LogisticRegression(**{"C": 1.0, "max_iter": 2000, **p})
        if familia == "ridgeclf":  # sin predict_proba -> se calibra
            return CalibratedClassifierCV(linear_model.RidgeClassifier(**{"alpha": 1.0, **p}), cv=3)
        if familia == "lda":
            return discriminant_analysis.LinearDiscriminantAnalysis(**p)
        if familia == "nb":
            return naive_bayes.GaussianNB(**p)
        if familia == "hgb":
            return ensemble.HistGradientBoostingClassifier(**{"random_state": SEMILLA, **p})
        if familia == "rf":
            return ensemble.RandomForestClassifier(**{"n_estimators": 200, "min_samples_leaf": 20, "n_jobs": -1, "random_state": SEMILLA, **p})
        if familia == "et":
            return ensemble.ExtraTreesClassifier(**{"n_estimators": 200, "min_samples_leaf": 20, "n_jobs": -1, "random_state": SEMILLA, **p})
        if familia == "knn":
            return neighbors.KNeighborsClassifier(**{"n_neighbors": 50, "n_jobs": -1, **p})
        if familia == "mlp":
            return neural_network.MLPClassifier(**{"hidden_layer_sizes": (64, 32), "early_stopping": True, "max_iter": 300, "random_state": SEMILLA, **p})
        if familia == "lgbm":
            import lightgbm as lgb
            return lgb.LGBMClassifier(**{"n_estimators": 400, "learning_rate": 0.05, "verbose": -1, "random_state": SEMILLA, **p})
        if familia == "xgb":
            import xgboost as xgb
            return xgb.XGBClassifier(**{"n_estimators": 400, "learning_rate": 0.05, "tree_method": "hist", "random_state": SEMILLA, "n_jobs": -1, "eval_metric": "logloss", **p})
    raise ValueError(f"Familia desconocida: {familia} ({tarea})")


def espacio_busqueda(trial, familia: str, tarea: str = "reg") -> dict:
    """Espacios de Optuna por familia (regresión y clasificación comparten los de árboles)."""
    f = trial.suggest_float
    i = trial.suggest_int
    c = trial.suggest_categorical
    if familia == "ridge":
        return {"alpha": f("alpha", 1e-2, 1e5, log=True)}
    if familia == "lasso":
        return {"alpha": f("alpha", 1e-4, 5.0, log=True)}
    if familia == "elasticnet":
        return {"alpha": f("alpha", 1e-4, 5.0, log=True), "l1_ratio": f("l1_ratio", 0.05, 0.95)}
    if familia == "huber":
        return {"epsilon": f("epsilon", 1.05, 2.5), "alpha": f("alpha", 1e-6, 1.0, log=True)}
    if familia == "linearsvr":
        return {"C": f("C", 1e-3, 10, log=True), "epsilon": f("epsilon", 0.0, 3.0)}
    if familia == "logreg":
        return {"C": f("C", 1e-4, 100, log=True)}
    if familia == "ridgeclf":
        return {"alpha": f("alpha", 1e-2, 1e5, log=True)}
    if familia in ("lda", "nb"):
        return {}
    if familia == "hgb":
        p = {"learning_rate": f("learning_rate", 0.01, 0.2, log=True), "max_depth": i("max_depth", 2, 8),
             "max_leaf_nodes": i("max_leaf_nodes", 8, 64), "min_samples_leaf": i("min_samples_leaf", 20, 600, log=True),
             "l2_regularization": f("l2_regularization", 1e-3, 30, log=True), "max_iter": i("max_iter", 100, 600)}
        if tarea == "reg":
            p["loss"] = c("loss", ["squared_error", "absolute_error"])
        return p
    if familia == "lgbm":
        return {"n_estimators": i("n_estimators", 100, 800), "learning_rate": f("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": i("num_leaves", 8, 128, log=True), "min_child_samples": i("min_child_samples", 20, 600, log=True),
                "subsample": f("subsample", 0.5, 1.0), "subsample_freq": 1, "colsample_bytree": f("colsample_bytree", 0.4, 1.0),
                "reg_lambda": f("reg_lambda", 1e-3, 50, log=True)}
    if familia == "xgb":
        return {"n_estimators": i("n_estimators", 100, 800), "learning_rate": f("learning_rate", 0.01, 0.2, log=True),
                "max_depth": i("max_depth", 2, 8), "min_child_weight": f("min_child_weight", 1, 200, log=True),
                "subsample": f("subsample", 0.5, 1.0), "colsample_bytree": f("colsample_bytree", 0.4, 1.0),
                "reg_lambda": f("reg_lambda", 1e-3, 50, log=True)}
    if familia in ("rf", "et"):
        return {"n_estimators": i("n_estimators", 100, 400), "max_depth": i("max_depth", 4, 24),
                "min_samples_leaf": i("min_samples_leaf", 5, 300, log=True), "max_features": f("max_features", 0.2, 1.0)}
    if familia == "knn":
        return {"n_neighbors": i("n_neighbors", 5, 300, log=True), "weights": c("weights", ["uniform", "distance"])}
    if familia == "mlp":
        return {"hidden_layer_sizes": c("hidden_layer_sizes", [(32,), (64,), (64, 32), (128, 64)]),
                "alpha": f("alpha", 1e-6, 1e-1, log=True), "learning_rate_init": f("learning_rate_init", 1e-4, 1e-2, log=True)}
    raise ValueError(familia)


def crear_preprocesador(num: list[str], cat: list[str]):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    # add_indicator: una variable 100% faltante en un año (p. ej. DELTA_RECIENTE_SEC en 2015) queda
    # marcada explícitamente en vez de confundirse con el valor mediano.
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median", add_indicator=True)),
                          ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat),
    ], verbose_feature_names_out=True)


def columnas_utiles(df_train: pd.DataFrame, cols: list[str], min_cobertura: float = 0.01) -> list[str]:
    """Verifica que cada variable declarada tenga datos en el entrenamiento y devuelve la lista COMPLETA.

    Antes descartaba en silencio las columnas vacías, y por eso el modelo validado (sin esas columnas) no
    era el desplegado (con ellas). Ahora una variable vacía es un error de especificación.
    """
    vacias = [c for c in cols if df_train[c].notna().mean() < min_cobertura]
    if vacias:
        raise ValueError(f"Variables sin datos en el entrenamiento ({sorted(df_train['AELEC'].unique())}): {vacias}")
    return list(cols)


def ln_eval(df: pd.DataFrame) -> pd.Series:
    """Lista nominal as-of (t-1) para ordenar y ponderar en la evaluación, igual que en el despliegue 2027.

    Ordenar por 'volumen' con la LN de t usaba un dato que en 2027 no existirá. Si la sección no existía en
    t-1 se usa la LN de t (secciones nuevas).
    """
    return df["LN_PREV"].fillna(df["LN"]).astype("float64")


class ModeloAbstencion:
    """Regresión de la abstención (nivel o cambio) con reconstrucción del nivel.

    predict() siempre devuelve la abstención estimada en % (0-100).
    """

    tarea = "reg"

    def __init__(self, familia: str, params: dict | None = None, conf: ConfigVariables | None = None):
        self.familia, self.params = familia, dict(params or {})
        self.conf = conf or ConfigVariables()

    def _y(self, df):
        return (df["DELTA_ABST_COMPARABLE"] if self.conf.objetivo == "delta" else df["TASA_ABSTENCION"]).to_numpy("float64")

    def fit(self, df: pd.DataFrame, y_override: np.ndarray | None = None):
        from sklearn.pipeline import Pipeline
        self.num_ = columnas_utiles(df, self.conf.num())
        self.cat_ = [c for c in self.conf.cat() if df[c].nunique() > 1 or c == "TIPOSEC"]
        self.pipe_ = Pipeline([("prep", crear_preprocesador(self.num_, self.cat_)),
                               ("est", crear_estimador(self.familia, self.params, "reg"))])
        y = self._y(df) if y_override is None else y_override
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.pipe_.fit(df[self.num_ + self.cat_], y)
        return self

    def predict_raw(self, df):
        return self.pipe_.predict(df[self.num_ + self.cat_])

    def predict(self, df):
        raw = self.predict_raw(df)
        if self.conf.objetivo == "delta":
            raw = df["ABST_LAG_COMPARABLE"].to_numpy("float64") + raw
        return np.clip(raw, 0.0, 100.0)

    def nombre(self):
        return f"{self.familia}[{self.conf.etiqueta()}]"


class ReferenciaT2:
    """Línea base del proyecto: y_t = y_{t-2}."""
    tarea = "reg"
    familia = "referencia"

    def __init__(self, conf=None):
        self.conf = conf or ConfigVariables()

    def fit(self, df, y_override=None):
        return self

    def predict(self, df):
        return df["ABST_LAG_COMPARABLE"].to_numpy("float64")


class ReferenciaDeriva:
    """y_t = y_{t-2} + cambio medio del entrenamiento (por régimen si existe).

    Aísla cuánto del "beneficio" de un modelo del cambio es solo su intercepto.
    """
    tarea = "reg"
    familia = "referencia_deriva"

    def __init__(self, conf=None):
        self.conf = conf or ConfigVariables()

    def fit(self, df, y_override=None):
        d = df["DELTA_ABST_COMPARABLE"]
        self.global_ = float(d.mean())
        self.por_tipo_ = d.groupby(df["TIPO_ELECCION"]).mean().to_dict()
        return self

    def predict(self, df):
        deriva = df["TIPO_ELECCION"].map(self.por_tipo_).fillna(self.global_).to_numpy("float64")
        return np.clip(df["ABST_LAG_COMPARABLE"].to_numpy("float64") + deriva, 0, 100)


class ReferenciaT1Deriva:
    """Referencia fuerte: y_t = y_{t-1} + brecha entre regímenes observada la vez anterior.

    La brecha se estima SIN entrenamiento y sin mirar t: media de (y_{t-2} - y_{t-3}) en las secciones de la
    propia elección (p. ej. para 2027 = media de 2021 - 2018). Así funciona aunque el entrenamiento no tenga
    el mismo tipo de elección (fold 2015 -> 2018). Si falta y_{t-1}, se usa y_{t-2} con su propio
    desplazamiento medio, de modo que el nivel quede alineado.
    Motivo: en otros equipos del reto, repetir la elección inmediata anterior le gana a repetir la comparable
    (2021), así que el criterio de éxito debe incluirla.
    """
    tarea = "reg"
    familia = "referencia_t1"

    def __init__(self, conf=None):
        self.conf = conf or ConfigVariables()

    def fit(self, df, y_override=None):
        return self

    def predict(self, df):
        out = np.full(len(df), np.nan)
        for anio in pd.unique(df["AELEC"]):
            m = (df["AELEC"] == anio).to_numpy()
            d = df.loc[m]
            brecha = float(np.nanmean(d["BRECHA_T2_T3"])) if d["BRECHA_T2_T3"].notna().any() else 0.0
            p1 = d["ABST_LAG_INMEDIATO"].to_numpy("float64") + brecha
            p2 = d["ABST_LAG_COMPARABLE"].to_numpy("float64")
            ambos = np.isfinite(p1) & np.isfinite(p2)
            ajuste = float(np.mean(p1[ambos] - p2[ambos])) if ambos.any() else 0.0
            out[m] = np.where(np.isfinite(p1), p1, p2 + ajuste)
        return np.clip(out, 0, 100)


class ModeloRiesgo:
    """Clasificación de riesgo alto. predict() devuelve la probabilidad (score) de riesgo alto."""
    tarea = "clf"

    def __init__(self, familia: str, params: dict | None = None, conf: ConfigVariables | None = None):
        self.familia, self.params = familia, dict(params or {})
        self.conf = conf or ConfigVariables(objetivo="riesgo")

    def fit(self, df, y=None):
        from sklearn.pipeline import Pipeline
        self.num_ = columnas_utiles(df, self.conf.num())
        self.cat_ = [c for c in self.conf.cat() if df[c].nunique() > 1 or c == "TIPOSEC"]
        self.pipe_ = Pipeline([("prep", crear_preprocesador(self.num_, self.cat_)),
                               ("est", crear_estimador(self.familia, self.params, "clf"))])
        y = df["RIESGO_ALTO"].to_numpy() if y is None else y
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.pipe_.fit(df[self.num_ + self.cat_], y)
        return self

    def predict(self, df):
        return self.pipe_.predict_proba(df[self.num_ + self.cat_])[:, 1]

    def nombre(self):
        return f"{self.familia}[{self.conf.etiqueta()}]"


class ScoreReferencia:
    """Clasificación: ordena por la abstención de t-2 (o su percentil)."""
    tarea = "clf"
    familia = "referencia"

    def fit(self, df, y=None):
        return self

    def predict(self, df):
        return df["ABST_LAG_COMPARABLE_PCTL"].to_numpy("float64")


class ScoreReferenciaT1:
    """Clasificación: ordena por la referencia t-1 + brecha (solo importa el orden dentro de la elección)."""
    tarea = "clf"
    familia = "referencia_t1"

    def fit(self, df, y=None):
        return self

    def predict(self, df):
        p = pd.Series(ReferenciaT1Deriva().predict(df), index=df.index)
        return p.groupby(df["AELEC"]).rank(pct=True).to_numpy("float64")


class Ensamble:
    """Promedio ponderado de modelos ya configurados (mismo tipo de salida)."""

    def __init__(self, modelos: list, pesos: list[float] | None = None):
        self.modelos = modelos
        self.pesos = np.asarray(pesos if pesos is not None else [1.0] * len(modelos), dtype=float)
        self.pesos = self.pesos / self.pesos.sum()
        self.tarea = modelos[0].tarea
        self.familia = "ensamble"

    def fit(self, df, y=None):
        for m in self.modelos:
            m.fit(df) if y is None else m.fit(df, y)
        return self

    def predict(self, df):
        return np.sum([w * m.predict(df) for w, m in zip(self.pesos, self.modelos)], axis=0)

    def nombre(self):
        return "ensamble(" + " + ".join(f"{w:.2f}·{m.familia}" for w, m in zip(self.pesos, self.modelos)) + ")"


def instanciar(especificacion: dict):
    """Reconstruye un modelo desde el JSON de configuración elegida."""
    tipo = especificacion["tipo"]
    if tipo == "ensamble":
        return Ensamble([instanciar(m) for m in especificacion["miembros"]], especificacion["pesos"])
    conf = ConfigVariables.from_dict(especificacion["conf"])
    if tipo == "reg":
        return ModeloAbstencion(especificacion["familia"], especificacion.get("params"), conf)
    if tipo == "clf":
        return ModeloRiesgo(especificacion["familia"], especificacion.get("params"), conf)
    if tipo == "referencia":
        return ReferenciaT2(conf)
    if tipo == "referencia_deriva":
        return ReferenciaDeriva(conf)
    if tipo == "referencia_t1":
        return ReferenciaT1Deriva(conf)
    raise ValueError(tipo)


def especificacion(modelo) -> dict:
    if isinstance(modelo, Ensamble):
        return {"tipo": "ensamble", "pesos": modelo.pesos.tolist(), "miembros": [especificacion(m) for m in modelo.modelos]}
    if isinstance(modelo, ReferenciaT2):
        return {"tipo": "referencia", "conf": modelo.conf.to_dict()}
    if isinstance(modelo, ReferenciaDeriva):
        return {"tipo": "referencia_deriva", "conf": modelo.conf.to_dict()}
    if isinstance(modelo, ReferenciaT1Deriva):
        return {"tipo": "referencia_t1", "conf": modelo.conf.to_dict()}
    return {"tipo": modelo.tarea, "familia": modelo.familia, "params": modelo.params, "conf": modelo.conf.to_dict()}


# ==============================================================================
# 7. MÉTRICAS
# ==============================================================================
def _captura(score: np.ndarray, nv: np.ndarray, top: float) -> float:
    n_top = max(1, int(len(score) * top))
    idx = np.argpartition(-score, n_top - 1)[:n_top] if n_top < len(score) else np.arange(len(score))
    return float(nv[idx].sum() / nv.sum() * 100)


def _top_idx(score, top):
    n_top = max(1, int(len(score) * top))
    return np.argpartition(-score, n_top - 1)[:n_top] if n_top < len(score) else np.arange(len(score))


# Cada métrica por separado: el bootstrap y las permutaciones solo calculan la que necesitan.
METRICAS_REG = {
    "mae": lambda y, p, ln, nv, top: float(np.mean(np.abs(y - p))),
    "mae_ln": lambda y, p, ln, nv, top: float(np.average(np.abs(y - p), weights=ln)),
    "sesgo": lambda y, p, ln, nv, top: float(np.mean(y - p)),
    "mae_sin_sesgo": lambda y, p, ln, nv, top: float(np.mean(np.abs((y - p) - np.mean(y - p)))),
    "spearman": lambda y, p, ln, nv, top: float(spearmanr(y, p).statistic),
    "captura_tasa": lambda y, p, ln, nv, top: _captura(p, nv, top),
    "captura_volumen": lambda y, p, ln, nv, top: _captura(p * ln, nv, top),
}


def _ap(y, s, nv, top):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, s))


def _auc(y, s, nv, top):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s))


METRICAS_CLF = {
    "ap": _ap,
    "roc_auc": _auc,
    "precision_top": lambda y, s, nv, top: float(y[_top_idx(s, top)].mean()),
    "recall_top": lambda y, s, nv, top: float(y[_top_idx(s, top)].sum() / max(y.sum(), 1)),
    "lift_top": lambda y, s, nv, top: float(y[_top_idx(s, top)].mean() / y.mean()) if y.mean() > 0 else np.nan,
    "captura_nv_top": lambda y, s, nv, top: _captura(s, nv, top),
}


def metricas_regresion(y, yhat, ln, nv, top: float = 0.10) -> dict:
    """Métricas de estimación y de priorización.

    * mae_sin_sesgo: MAE después de quitar el error medio (oráculo del nivel nacional; diagnóstico).
    * captura_tasa: % de no votantes reales en el top-10% de secciones ordenadas por tasa estimada.
    * captura_volumen: igual, pero ordenando por no votantes esperados (tasa × LN).
    """
    y, yhat, ln, nv = (np.asarray(a, dtype="float64") for a in (y, yhat, ln, nv))
    return {k: f(y, yhat, ln, nv, top) for k, f in METRICAS_REG.items()}


def metricas_clasificacion(y, score, nv, top: float = 0.10) -> dict:
    """Métricas que no dependen de un umbral arbitrario + métricas al presupuesto (top-k)."""
    from sklearn.metrics import brier_score_loss
    y = np.asarray(y).astype(int)
    score = np.asarray(score, dtype="float64")
    nv = np.asarray(nv, dtype="float64")
    out = {k: f(y, score, nv, top) for k, f in METRICAS_CLF.items()}
    out["prevalencia"] = float(y.mean())
    if score.min() >= 0 and score.max() <= 1:
        out["brier"] = float(brier_score_loss(y, score))
    return out


MAYOR_ES_MEJOR = {"mae": False, "mae_ln": False, "mae_sin_sesgo": False, "sesgo": None, "spearman": True,
                  "captura_tasa": True, "captura_volumen": True, "ap": True, "roc_auc": True,
                  "precision_top": True, "recall_top": True, "lift_top": True, "captura_nv_top": True, "brier": False}


def evaluar(modelo, df_test: pd.DataFrame, top: float = 0.10) -> dict:
    pred = modelo.predict(df_test)
    if getattr(modelo, "tarea", "reg") == "clf":
        return metricas_clasificacion(df_test["RIESGO_ALTO"].to_numpy(), pred, df_test["NV"].to_numpy(), top)
    return metricas_regresion(df_test["TASA_ABSTENCION"].to_numpy(), pred, ln_eval(df_test).to_numpy(),
                              df_test["NV"].to_numpy(), top)


def datos_fold(df_mod: pd.DataFrame, anios_train: list[int], anio_test: int):
    return df_mod[df_mod["AELEC"].isin(anios_train)], df_mod[df_mod["AELEC"] == anio_test]


def validar_en_folds(fabrica: Callable[[], object], df_mod: pd.DataFrame, folds: list[tuple[list[int], int]],
                     top: float = 0.10, devolver_pred: bool = False, max_train: int | None = None):
    """Entrena una instancia nueva por fold. Devuelve DataFrame de métricas por fold (+ predicciones).

    max_train: submuestra del ENTRENAMIENTO (nunca de la validación) para acelerar búsquedas de
    modelos costosos. Los modelos finales se entrenan sin submuestreo.
    """
    filas, preds = [], {}
    for tr_anios, te_anio in folds:
        tr, te = datos_fold(df_mod, tr_anios, te_anio)
        if max_train is not None and len(tr) > max_train:
            tr = tr.sample(max_train, random_state=SEMILLA)
        m = fabrica().fit(tr)
        p = m.predict(te)
        met = (metricas_clasificacion(te["RIESGO_ALTO"].to_numpy(), p, te["NV"].to_numpy(), top)
               if getattr(m, "tarea", "reg") == "clf" else
               metricas_regresion(te["TASA_ABSTENCION"].to_numpy(), p, ln_eval(te).to_numpy(), te["NV"].to_numpy(), top))
        filas.append({"train": "+".join(map(str, tr_anios)), "val": te_anio, **met})
        preds[te_anio] = p
    res = pd.DataFrame(filas)
    return (res, preds) if devolver_pred else res


# ==============================================================================
# 8. INFERENCIA: BOOTSTRAP POR BLOQUES Y PERMUTACIONES
# ==============================================================================
def _indices_por_bloque(bloques: np.ndarray):
    codigos, inv = np.unique(np.asarray(bloques).astype(str), return_inverse=True)
    orden = np.argsort(inv, kind="stable")
    cortes = np.cumsum(np.bincount(inv))[:-1]
    return np.split(orden, cortes), inv, len(codigos)


def bootstrap_bloques(fn_metrica: Callable[[np.ndarray], float], bloques: np.ndarray, n_boot: int = 500,
                      seed: int = SEMILLA, alpha: float = 0.05) -> dict:
    """IC por bootstrap de bloques (municipios). fn_metrica recibe un arreglo de índices."""
    grupos, _, G = _indices_por_bloque(bloques)
    rng = np.random.default_rng(seed)
    vals = np.empty(n_boot)
    for b in range(n_boot):
        sel = rng.integers(0, G, G)
        idx = np.concatenate([grupos[g] for g in sel])
        vals[b] = fn_metrica(idx)
    return {"ic_inf": float(np.nanquantile(vals, alpha / 2)), "ic_sup": float(np.nanquantile(vals, 1 - alpha / 2)),
            "se": float(np.nanstd(vals, ddof=1))}


def _fn_metrica_desde_nombre(nombre: str, y, ln, nv, top=0.10, tarea="reg"):
    if tarea == "clf":
        f = METRICAS_CLF[nombre]
        y = np.asarray(y).astype(int)
        return lambda score, idx=slice(None): f(y[idx], np.asarray(score)[idx], nv[idx], top)
    f = METRICAS_REG[nombre]
    return lambda pred, idx=slice(None): f(y[idx], np.asarray(pred)[idx], ln[idx], nv[idx], top)


def comparar_con_ic(preds: dict[str, np.ndarray], df_test: pd.DataFrame, referencia: str, metricas: list[str],
                    tarea: str = "reg", n_boot: int = 500, top: float = 0.10, seed: int = SEMILLA) -> pd.DataFrame:
    """Tabla: métrica puntual, IC95% por bloques y diferencia contra `referencia` con su IC."""
    y = (df_test["RIESGO_ALTO"] if tarea == "clf" else df_test["TASA_ABSTENCION"]).to_numpy("float64")
    ln, nv = ln_eval(df_test).to_numpy("float64"), df_test["NV"].to_numpy("float64")
    bloques = df_test["BLOQUE_MPIO"].to_numpy()
    filas = []
    for nombre, p in preds.items():
        for met in metricas:
            f = _fn_metrica_desde_nombre(met, y, ln, nv, top, tarea)
            punto = f(p)
            ic = bootstrap_bloques(lambda idx: f(p, idx), bloques, n_boot, seed)
            fila = {"modelo": nombre, "metrica": met, "valor": punto, "ic_inf": ic["ic_inf"], "ic_sup": ic["ic_sup"]}
            if nombre != referencia:
                pr = preds[referencia]
                icd = bootstrap_bloques(lambda idx: f(p, idx) - f(pr, idx), bloques, n_boot, seed)
                fila.update({"dif_vs_ref": punto - f(pr), "dif_ic_inf": icd["ic_inf"], "dif_ic_sup": icd["ic_sup"]})
            filas.append(fila)
    return pd.DataFrame(filas)


def prueba_permutacion_pareada(pred_a: np.ndarray, pred_b: np.ndarray, df_test: pd.DataFrame, metrica: str,
                               tarea: str = "reg", n_perm: int = 1000, top: float = 0.10, seed: int = SEMILLA) -> dict:
    """H0: los modelos A y B son intercambiables.

    En cada permutación se intercambian las predicciones de A y B para municipios completos (no
    secciones sueltas, por la dependencia espacial) y se recalcula la diferencia de la métrica.
    p-valor bilateral con corrección +1.
    """
    y = (df_test["RIESGO_ALTO"] if tarea == "clf" else df_test["TASA_ABSTENCION"]).to_numpy("float64")
    ln, nv = ln_eval(df_test).to_numpy("float64"), df_test["NV"].to_numpy("float64")
    f = _fn_metrica_desde_nombre(metrica, y, ln, nv, top, tarea)
    obs = f(pred_a) - f(pred_b)
    _, inv, G = _indices_por_bloque(df_test["BLOQUE_MPIO"].to_numpy())
    rng = np.random.default_rng(seed)
    difs = np.empty(n_perm)
    for k in range(n_perm):
        swap = rng.random(G) < 0.5
        s = swap[inv]
        pa = np.where(s, pred_b, pred_a)
        pb = np.where(s, pred_a, pred_b)
        difs[k] = f(pa) - f(pb)
    p = (1 + np.sum(np.abs(difs) >= abs(obs))) / (n_perm + 1)
    return {"metrica": metrica, "dif_observada": float(obs), "p_valor": float(p), "n_perm": n_perm}


def prueba_permutacion_etiquetas(fabrica: Callable[[], object], df_train: pd.DataFrame, df_test: pd.DataFrame,
                                 metrica: str, n_perm: int = 100, top: float = 0.10, seed: int = SEMILLA) -> dict:
    """H0: no hay relación entre variables y objetivo (equivalente temporal de permutation_test_score).

    Se permuta el objetivo del entrenamiento DENTRO de cada elección (respeta el nivel de cada año), se
    reentrena y se evalúa en el año de prueba. Para el modelo del cambio, la hipótesis nula equivale
    a "solo sirve el intercepto" (≈ referencia + deriva).
    """
    rng = np.random.default_rng(seed)
    m = fabrica().fit(df_train)
    tarea = getattr(m, "tarea", "reg")
    obs = evaluar(m, df_test, top)[metrica]
    col_y = "RIESGO_ALTO" if tarea == "clf" else (
        "DELTA_ABST_COMPARABLE" if getattr(m, "conf", ConfigVariables()).objetivo == "delta" else "TASA_ABSTENCION")
    y_orig = df_train[col_y].to_numpy()
    grupos = [np.flatnonzero(df_train["AELEC"].to_numpy() == a) for a in df_train["AELEC"].unique()]
    nulos = np.empty(n_perm)
    for k in range(n_perm):
        y_perm = y_orig.copy()
        for g in grupos:
            y_perm[g] = y_orig[g][rng.permutation(len(g))]
        mk = fabrica().fit(df_train, y_perm)
        nulos[k] = evaluar(mk, df_test, top)[metrica]
    mejor = MAYOR_ES_MEJOR.get(metrica, True)
    p = (1 + np.sum(nulos >= obs if mejor else nulos <= obs)) / (n_perm + 1)
    return {"metrica": metrica, "observado": float(obs), "nulo_media": float(nulos.mean()),
            "nulo_p95": float(np.quantile(nulos, 0.95 if mejor else 0.05)), "p_valor": float(p),
            "n_perm": n_perm, "nulos": nulos}


# ==============================================================================
# 9. INTERPRETABILIDAD
# ==============================================================================
def importancia_permutacion(modelo, df_test: pd.DataFrame, metrica: str, columnas: list[str] | None = None,
                            n_repeticiones: int = 5, top: float = 0.10, seed: int = SEMILLA) -> pd.DataFrame:
    """Importancia por permutación a nivel de variable ORIGINAL (las one-hot se permutan juntas).

    Cada variable se permuta dentro de cada elección; la importancia es cuánto EMPEORA la métrica.
    """
    rng = np.random.default_rng(seed)
    base = evaluar(modelo, df_test, top)[metrica]
    mejor = MAYOR_ES_MEJOR.get(metrica, True)
    if columnas is None:
        miembros = modelo.modelos if isinstance(modelo, Ensamble) else [modelo]
        columnas = sorted({c for m in miembros for c in m.num_ + m.cat_})
    filas = []
    for col in columnas:
        caidas = []
        for _ in range(n_repeticiones):
            d = df_test.copy()
            d[col] = d[col].to_numpy()[rng.permutation(len(d))]
            # Nota: en el modelo del cambio ABST_LAG_COMPARABLE también es la base de reconstrucción,
            # así que su importancia incluye el ancla (es la importancia "total" de la variable).
            v = evaluar(modelo, d, top)[metrica]
            caidas.append(base - v if mejor else v - base)
        filas.append({"variable": col, "importancia_media": float(np.mean(caidas)), "importancia_sd": float(np.std(caidas, ddof=1))})
    return pd.DataFrame(filas).sort_values("importancia_media", ascending=False).reset_index(drop=True)


def _nombre_original(nombre_transformado: str, num: list[str], cat: list[str]) -> str:
    n = nombre_transformado.split("__", 1)[-1]
    if n.startswith("missingindicator_"):
        n = n.replace("missingindicator_", "")
    for c in sorted(cat, key=len, reverse=True):
        if n.startswith(c + "_") or n == c:
            return c
    return n


def shap_modelo(modelo, df_explicar: pd.DataFrame, df_fondo: pd.DataFrame, max_explicar: int = 3000,
                max_fondo: int = 300, seed: int = SEMILLA):
    """Valores SHAP agregados a variables originales.

    * Lineales -> LinearExplainer; árboles -> TreeExplainer; resto -> PermutationExplainer.
    * Ensambles: SHAP es aditivo, así que el SHAP del promedio ponderado es el promedio ponderado de
      los SHAP de cada miembro (mismo fondo).
    * Para el modelo del cambio, SHAP explica Δ̂ (la corrección sobre t-2), no el nivel.
    Devuelve (DataFrame shap [filas × variables], DataFrame de valores de las variables).
    """
    import shap
    rng = np.random.default_rng(seed)
    ex = df_explicar.iloc[rng.permutation(len(df_explicar))[:max_explicar]]
    fo = df_fondo.iloc[rng.permutation(len(df_fondo))[:max_fondo]]
    if isinstance(modelo, Ensamble):
        partes = [shap_modelo(m, ex, fo, max_explicar, max_fondo, seed)[0] for m in modelo.modelos]
        cols = sorted(set().union(*[p.columns for p in partes]))
        total = sum(w * p.reindex(columns=cols, fill_value=0.0) for w, p in zip(modelo.pesos, partes))
        return total, ex
    prep, est = modelo.pipe_.named_steps["prep"], modelo.pipe_.named_steps["est"]
    Xe = prep.transform(ex[modelo.num_ + modelo.cat_])
    Xf = prep.transform(fo[modelo.num_ + modelo.cat_])
    nombres = prep.get_feature_names_out()
    es_clf = modelo.tarea == "clf"
    fam = modelo.familia
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if fam in ("ridge", "lasso", "elasticnet", "huber", "linearsvr", "logreg"):
            expl = shap.LinearExplainer(est, Xf)
            sv = expl.shap_values(Xe)
        elif fam in ("hgb", "lgbm", "xgb", "rf", "et"):
            expl = shap.TreeExplainer(est, Xf, feature_perturbation="interventional",
                                      model_output="probability" if es_clf else "raw")
            sv = expl.shap_values(Xe, check_additivity=False)
        else:
            f = (lambda X: est.predict_proba(X)[:, 1]) if es_clf else est.predict
            expl = shap.PermutationExplainer(f, shap.maskers.Independent(Xf, max_samples=len(Xf)))
            sv = expl(Xe[:1000], silent=True).values   # explicador por permutación: costoso, se limita a 1000 filas
            ex = ex.iloc[:1000]
    sv = np.asarray(sv)
    if sv.ndim == 3:  # (n, p, clases)
        sv = sv[:, :, 1]
    df_sv = pd.DataFrame(sv, columns=nombres, index=ex.index)
    grupos = {n: _nombre_original(n, modelo.num_, modelo.cat_) for n in nombres}
    df_sv = df_sv.T.groupby(pd.Series(grupos)).sum().T
    return df_sv, ex


# ==============================================================================
# 10. SCREENING (LazyPredict con respaldo manual)
# ==============================================================================
def matriz_lazy(df: pd.DataFrame, conf: ConfigVariables, columnas: list[str] | None = None):
    """Matriz numérica para LazyPredict (one-hot propio para no depender de cómo detecta categóricas).

    Si `columnas` se pasa (las del entrenamiento), la matriz se alinea a ellas.
    """
    num = columnas_utiles(df, conf.num()) if columnas is None else [c for c in conf.num() if c in columnas]
    # Las categóricas de un solo valor en el entrenamiento se omiten, igual que en ModeloAbstencion.fit
    cats = [c for c in conf.cat() if columnas is not None or df[c].nunique() > 1 or c == "TIPOSEC"]
    X = pd.concat([df[num].astype("float64"),
                   pd.get_dummies(df[cats].astype(str), dtype="float64")], axis=1)
    if columnas is not None:
        X = X.reindex(columns=columnas, fill_value=0.0)
    return X, list(X.columns)


def screening_lazy(X_tr, y_tr, X_te, y_te, tarea="reg", excluir=LAZY_EXCLUIR, timeout=300, verbose=0):
    """Corre LazyRegressor/LazyClassifier y devuelve (tabla, predicciones/scores por modelo).

    Para clasificación se piden probabilidades reentrenando los modelos con predict_proba (LazyPredict
    solo guarda clases predichas). Si LazyPredict no está disponible o falla, se usa un barrido manual
    equivalente sobre los estimadores de scikit-learn.
    """
    try:
        import lazypredict.Supervised as LS
        lista = LS.REGRESSORS if tarea == "reg" else LS.CLASSIFIERS
        nombres = [n for n, _ in lista if n not in excluir]
        if tarea == "reg":
            lz = LS.LazyRegressor(verbose=verbose, ignore_warnings=True, predictions=True, regressors=nombres,
                                  timeout=timeout, random_state=SEMILLA)
            tabla, pred = lz.fit(X_tr, X_te, y_tr, y_te)
            return tabla, {c: pred[c].to_numpy() for c in pred.columns}, "lazypredict"
        lz = LS.LazyClassifier(verbose=verbose, ignore_warnings=True, predictions=False, classifiers=nombres,
                               timeout=timeout, random_state=SEMILLA)
        tabla = lz.fit(X_tr, X_te, y_tr, y_te)
        tabla = tabla[0] if isinstance(tabla, tuple) else tabla
        scores = {}
        modelos = getattr(lz, "models", {}) or {}
        for nombre, pipe in modelos.items():
            try:
                if hasattr(pipe, "predict_proba"):
                    scores[nombre] = pipe.predict_proba(X_te)[:, 1]
                elif hasattr(pipe, "decision_function"):
                    scores[nombre] = pipe.decision_function(X_te)
            except Exception:  # noqa: BLE001
                pass
        return tabla, scores, "lazypredict"
    except Exception as e:  # noqa: BLE001
        print(f"[screening] LazyPredict no disponible o falló ({type(e).__name__}: {e}). Barrido manual.")
        return _screening_manual(X_tr, y_tr, X_te, tarea)


def _screening_manual(X_tr, y_tr, X_te, tarea):
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import OneHotEncoder, StandardScaler
    cat = [c for c in X_tr.columns if X_tr[c].dtype == object]
    num = [c for c in X_tr.columns if c not in cat]
    prep = ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
                              ("c", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat)])
    familias = FAMILIAS_REG if tarea == "reg" else FAMILIAS_CLF
    tabla, salida = [], {}
    for fam in familias:
        t0 = time.time()
        try:
            pipe = Pipeline([("p", prep), ("m", crear_estimador(fam, None, tarea))])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                pipe.fit(X_tr, y_tr)
            salida[fam] = pipe.predict(X_te) if tarea == "reg" else pipe.predict_proba(X_te)[:, 1]
            tabla.append({"Model": fam, "Time Taken": time.time() - t0})
        except Exception as e:  # noqa: BLE001
            print(f"  {fam}: {e}")
    return pd.DataFrame(tabla).set_index("Model"), salida, "manual"


def diversidad(preds: dict[str, np.ndarray], y: np.ndarray, tarea: str = "reg") -> pd.DataFrame:
    """Correlación entre ERRORES (regresión) o entre scores en rango (clasificación).

    Dos modelos buenos con errores muy correlacionados (>0.95) casi no ganan nada al combinarse.
    """
    if tarea == "reg":
        M = pd.DataFrame({k: y - v for k, v in preds.items()})
        return M.corr()
    return pd.DataFrame(preds).rank().corr()


def pesos_ensamble_simplex(preds_por_fold: list[dict[str, np.ndarray]], dfs_val: list[pd.DataFrame], metrica: str,
                           tarea: str = "reg", paso: float = 0.1, top: float = 0.10):
    """Busca pesos en una rejilla del símplex maximizando la métrica media en los folds de desarrollo."""
    import itertools
    nombres = list(preds_por_fold[0].keys())
    k = len(nombres)
    pasos = np.round(np.arange(0, 1 + 1e-9, paso), 6)
    mejor = MAYOR_ES_MEJOR.get(metrica, True)
    mejor_val, mejor_w = None, None
    for w in itertools.product(pasos, repeat=k):
        if abs(sum(w) - 1) > 1e-6:
            continue
        vals = []
        for preds, d in zip(preds_por_fold, dfs_val):
            p = sum(wi * preds[n] for wi, n in zip(w, nombres))
            met = (metricas_clasificacion(d["RIESGO_ALTO"].to_numpy(), p, d["NV"].to_numpy(), top) if tarea == "clf"
                   else metricas_regresion(d["TASA_ABSTENCION"].to_numpy(), p, ln_eval(d).to_numpy(), d["NV"].to_numpy(), top))
            vals.append(met[metrica])
        v = float(np.mean(vals))
        if mejor_val is None or (v > mejor_val if mejor else v < mejor_val):
            mejor_val, mejor_w = v, w
    return dict(zip(nombres, mejor_w)), mejor_val


def definir_riesgo(df: pd.DataFrame, definicion: str = "relativa", percentil: float = 75.0,
                   umbrales_absolutos: dict | None = None) -> pd.Series:
    """Etiqueta de riesgo alto.

    * 'relativa' (recomendada): la sección está en el cuartil superior de abstención DE SU ELECCIÓN.
      No depende del salto nacional, así que la prevalencia es 25% en todos los años y las métricas
      son comparables entre 2021 y 2024.
    * 'absoluta': supera un umbral fijo por tipo de elección (umbrales_absolutos = {'INTERMEDIA': x,
      'PRESIDENCIAL': y}), calculado con años de entrenamiento. Corrige el error original de aplicar
      el umbral presidencial a filas intermedias.
    """
    y = df["TASA_ABSTENCION"]
    if definicion == "relativa":
        corte = df.groupby("AELEC")["TASA_ABSTENCION"].transform(lambda s: np.nanpercentile(s, percentil))
        return (y >= corte).astype(int)
    if umbrales_absolutos is None:
        raise ValueError("Se requieren umbrales_absolutos por tipo de elección")
    return (y >= df["TIPO_ELECCION"].map(umbrales_absolutos)).astype(int)


# ==============================================================================
# 11. INCERTIDUMBRE Y NIVEL NACIONAL (notebook 06)
# ==============================================================================
def abstencion_nacional(df: pd.DataFrame) -> float:
    """Abstención ponderada observada de una elección: sum(NV) / sum(SV + NV) sobre secciones válidas."""
    v = df[df["VALIDO"]]
    return float(v["NV"].sum() / (v["NV"].sum() + v["SV"].sum()) * 100)


def residuos_relativos(y, pred) -> np.ndarray:
    """Residuo sin el error medio de la elección: separa el error relativo (entre secciones) del de nivel."""
    r = np.asarray(y, dtype="float64") - np.asarray(pred, dtype="float64")
    return r - np.nanmean(r)


def cuantiles_por_grupo(res: np.ndarray, grupos: np.ndarray, q=(0.1, 0.9)) -> dict:
    """Cuantiles empíricos del residuo por grupo (p. ej. TIPOSEC), con '_global' como respaldo."""
    s = pd.Series(res)
    out = {g: tuple(s[np.asarray(grupos) == g].quantile(list(q))) for g in pd.unique(grupos)}
    out["_global"] = tuple(s.quantile(list(q)))
    return out


def cobertura_intervalo(res: np.ndarray, grupos: np.ndarray, cuantiles: dict) -> pd.DataFrame:
    """Proporción de residuos (de OTRA elección) que caen dentro de los cuantiles calibrados."""
    lo = np.array([cuantiles.get(g, cuantiles["_global"])[0] for g in grupos])
    hi = np.array([cuantiles.get(g, cuantiles["_global"])[1] for g in grupos])
    dentro = (res >= lo) & (res <= hi)
    t = pd.DataFrame({"grupo": grupos, "dentro": dentro, "ancho": hi - lo})
    tab = t.groupby("grupo").agg(n=("dentro", "size"), cobertura=("dentro", "mean"), ancho_pp=("ancho", "mean"))
    tab.loc["TOTAL"] = [len(t), t["dentro"].mean(), t["ancho"].mean()]
    return tab


def desplazar_a_nivel(pred: np.ndarray, ln: np.ndarray, nivel_objetivo: float) -> np.ndarray:
    """Desplaza todas las predicciones por una constante para que el agregado ponderado sea nivel_objetivo."""
    pred = np.asarray(pred, dtype="float64")
    w = np.nan_to_num(np.asarray(ln, dtype="float64"))
    c = 0.0
    for _ in range(50):   # el recorte a [0, 100] hace que el desplazamiento no sea exacto en un paso
        actual = np.average(np.clip(pred + c, 0, 100), weights=w)
        if abs(actual - nivel_objetivo) < 1e-4:
            break
        c += nivel_objetivo - actual
    return np.clip(pred + c, 0, 100)


def nivel_intervalo_validado(res_a, g_a, res_b, g_b, objetivo: float = 0.80,
                             colas=(0.10, 0.09, 0.08, 0.075, 0.07, 0.06, 0.05, 0.04, 0.03, 0.025)):
    """Elige el intervalo más angosto cuya cobertura cruzada entre dos elecciones del MISMO tipo sea >= objetivo.

    Para cada cola c se calibran los cuantiles (c, 1-c) con una elección y se mide la cobertura en la otra, en
    ambos sentidos; gana la primera c cuya peor cobertura alcance el objetivo. Devuelve (c, tabla de pruebas).
    """
    filas = []
    for c in colas:
        cab = float(cobertura_intervalo(res_b, g_b, cuantiles_por_grupo(res_a, g_a, (c, 1 - c))).loc["TOTAL", "cobertura"])
        cba = float(cobertura_intervalo(res_a, g_a, cuantiles_por_grupo(res_b, g_b, (c, 1 - c))).loc["TOTAL", "cobertura"])
        filas.append({"cola": c, "cuantiles": f"P{c*100:g}–P{(1-c)*100:g}", "cobertura_a_en_b": cab, "cobertura_b_en_a": cba,
                      "peor": min(cab, cba)})
    tabla = pd.DataFrame(filas)
    ok = tabla[tabla["peor"] >= objetivo]
    return (float(ok["cola"].iloc[0]) if len(ok) else float(colas[-1])), tabla
