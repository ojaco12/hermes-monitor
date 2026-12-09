"""HERMES 64400 · Procesamiento satelital de embalses (módulo del proceso automático).

Mismas funciones y parámetros que el cuaderno 03_O3_Procesamiento_Dashboard_HERMES_GEE.ipynb
(versión O3-v1.0). El cuaderno sirve para revisar y explicar; este módulo corre cada día en
GitHub Actions con una cuenta de servicio de Earth Engine.
"""
from __future__ import annotations

import json
import os
import time
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import ee
import numpy as np
import pandas as pd
import requests

VERSION = "O3-v1.0"
TIPO_DATO = "observado"
PERIODO_INICIO = "2024-01-01"
PERIODO_FIN = (date.today().replace(day=1) + timedelta(days=32)).replace(day=1).isoformat()
ESCALA_M = int(os.environ.get("HERMES_ESCALA_M", "10"))
CRS = "EPSG:32618"

NUBOSIDAD_MAX_ESCENA = 80
CS_UMBRAL = 0.60
SCL_EXCLUIR = [0, 1, 3, 8, 9, 10, 11]
UMBRAL_VALIDO, UMBRAL_PARCIAL = 90, 60
PISO_MAX_PCT = 5

NDWI_UMBRAL = 0.0
S1_UMBRAL_DB = -18.0
JRC_ANIOS = (2017, 2021)
BUFFER_DOMINIO_M, BUFFER_INTERIOR_M = 100, 40
AREA_MIN_POLIGONO_M2 = 10_000

NECHAD_665 = {"A": 355.85, "B": 1.74, "C": 0.1728}
DOGLIOTTI = {"rojo": {"A": 228.1, "C": 0.1641}, "nir": {"A": 3078.9, "C": 0.2112}, "mezcla": (0.05, 0.07)}

RF_BANDAS = ["azul", "verde", "rojo", "nir", "swir1", "swir2", "ndwi", "mndwi"]
RF_ARBOLES, RF_MUESTRAS_CLASE, RF_MESES_ENTRENAMIENTO, RF_SEMILLA = 100, 1200, 12, 42
RF_ANILLO_M = (300, 1500)      # anillo de tierra para las etiquetas de "no agua"
RF_IOU_MIN = 0.7
RF_VERSION = "2"
JRC_OCC_AGUA = 80

HYBAS_NIVEL = 12
LLUVIA_IDS = ["JAXA/GPM_L3/GSMaP/v8/operational", "JAXA/GPM_L3/GSMaP/v9/operational"]
HANSEN_ID = "UMD/hansen/global_forest_change_2024_v1_12"
RADD_ID = "projects/radar-wur/raddalert/v1"
BOSQUE_COBERTURA_MIN = 30
N_CAPAS_MAX = 18

EMBALSES = {
    "amani": {"nombre": "Embalse Amaní (Central Miel I)", "region": "Norcasia, Caldas",
              "aoi": [-75.06, 5.42, -74.86, 5.63], "presa": [5.56056, -74.88667], "area_referencia_km2": 12.2,
              "caja_cuenca": [-75.75, 4.95, -74.75, 5.95], "series_por_escena": True},
    "betania": {"nombre": "Embalse de Betania", "region": "Huila",
                "aoi": [-75.62, 2.50, -75.30, 2.85], "presa": None, "area_referencia_km2": None,
                "caja_cuenca": [-76.80, 1.35, -75.15, 3.25], "series_por_escena": False},
}
claves = list(EMBALSES)

FUENTE_S2 = "Copernicus Sentinel-2 L2A · GEE COPERNICUS/S2_SR_HARMONIZED + GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED"
FUENTE_S1 = "Copernicus Sentinel-1 GRD IW VV · GEE COPERNICUS/S1_GRD"
FUENTE_JRC = "JRC Global Surface Water v1.4 · GEE JRC/GSW1_4"
FUENTE_LLUVIA = "JAXA GSMaP operacional (casi tiempo real) · GEE JAXA/GPM_L3/GSMaP"
FUENTE_HANSEN = "Hansen/UMD Global Forest Change v1.12 · GEE " + HANSEN_ID
FUENTE_RADD = "WUR RADD alerts · GEE " + RADD_ID

# Estado compartido (lo llena preparar_contexto)
V9_INICIO = None
GEOS, DOMINIOS, CUENCAS, ZONAS, COLS, INVENTARIOS, BOSQUE = {}, {}, {}, {}, {}, {}, {}


def inicializar(proyecto: str | None = None):
    """Autentica en Earth Engine.

    - GitHub Actions: federación de identidad (sin llaves). La acción google-github-actions/auth
      deja las credenciales temporales en GOOGLE_APPLICATION_CREDENTIALS.
    - Local: la sesión de `earthengine authenticate`.
    """
    proyecto = proyecto or os.environ.get("GEE_PROJECT")
    if os.environ.get("GOOGLE_APPLICATION_CREDENTIALS"):
        import google.auth
        cred, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/earthengine",
                                              "https://www.googleapis.com/auth/cloud-platform"])
        ee.Initialize(cred, project=proyecto)
    else:
        ee.Initialize(project=proyecto)
    print("Earth Engine listo · proyecto", proyecto, "· earthengine-api", ee.__version__, flush=True)


NOMBRES_S2 = ["azul", "verde", "rojo", "re1", "nir", "nir8a", "swir1", "swir2"]


BANDAS_S2 = ["B2", "B3", "B4", "B5", "B8", "B8A", "B11", "B12"]


INDICES = ["ndwi", "mndwi", "ndti", "razon_b04_b03", "ndssi", "ndci", "sst", "fnu"]


def _reducir(imagen, region, reductor, escala=None):
    return imagen.reduceRegion(reducer=reductor, geometry=region, scale=escala or ESCALA_M, crs=CRS,
                               maxPixels=1e10, tileScale=4)


def construir_dominio(clave):
    cfg = EMBALSES[clave]
    aoi = ee.Geometry.Rectangle(cfg["aoi"], "EPSG:4326", False)
    historia = (ee.ImageCollection("JRC/GSW1_4/YearlyHistory")
                .filterDate(f"{JRC_ANIOS[0]}-01-01", f"{JRC_ANIOS[1] + 1}-01-01"))
    frecuencia = historia.map(lambda i: i.select("waterClass").gte(2)).sum()
    agua_ref = frecuencia.gte(JRC_ANIOS[1] - JRC_ANIOS[0]).selfMask().toInt()
    vectores = agua_ref.reduceToVectors(geometry=aoi, scale=30, crs=CRS, geometryType="polygon",
                                        eightConnected=True, maxPixels=1e10)
    vectores = vectores.map(lambda f: f.set("area_m2", f.geometry().area(1)))
    mayor = ee.Feature(vectores.sort("area_m2", False).first())
    return aoi, mayor.geometry().simplify(30).transform("EPSG:4326", 1)


def indices_desde_reflectancia(refl):
    r = refl.select("rojo")
    n8a = refl.select("nir8a")
    sst = (r.multiply(NECHAD_665["A"]).divide(ee.Image(1).subtract(r.divide(NECHAD_665["C"])))
           .add(NECHAD_665["B"]).rename("sst"))
    t_rojo = r.multiply(DOGLIOTTI["rojo"]["A"]).divide(ee.Image(1).subtract(r.divide(DOGLIOTTI["rojo"]["C"])))
    t_nir = n8a.multiply(DOGLIOTTI["nir"]["A"]).divide(ee.Image(1).subtract(n8a.divide(DOGLIOTTI["nir"]["C"])))
    lo, hi = DOGLIOTTI["mezcla"]
    w = r.subtract(lo).divide(hi - lo).clamp(0, 1)
    fnu = t_rojo.multiply(ee.Image(1).subtract(w)).add(t_nir.multiply(w)).rename("fnu")
    return ee.Image.cat([
        refl.normalizedDifference(["verde", "nir"]).rename("ndwi"),        # McFeeters (1996)
        refl.normalizedDifference(["verde", "swir1"]).rename("mndwi"),     # Xu (2006)
        refl.normalizedDifference(["rojo", "verde"]).rename("ndti"),       # Lacaux et al. (2007)
        r.divide(refl.select("verde")).rename("razon_b04_b03"),            # Doxaran et al. (2002)
        refl.normalizedDifference(["azul", "nir"]).rename("ndssi"),        # Hossain et al. (2010)
        refl.normalizedDifference(["re1", "rojo"]).rename("ndci"),         # Mishra y Mishra (2012)
        sst, fnu])


def preparar_s2(img):
    scl = img.select("SCL")
    ok_scl = scl.remap(SCL_EXCLUIR, [0] * len(SCL_EXCLUIR), 1)
    cs = ee.Image(ee.Algorithms.If(img.bandNames().contains("cs_cdf"), img.select("cs_cdf"),
                                   ee.Image.constant(1).rename("cs_cdf")))
    valido = ok_scl.And(cs.gte(CS_UMBRAL)).rename("valido")
    huella = img.select("B3").mask().gt(0).selfMask().rename("huella")
    refl = img.select(BANDAS_S2).toFloat().divide(10000).max(0).rename(NOMBRES_S2)
    agua_scl = scl.eq(6).rename("agua_scl")
    piso = img.select(["B3", "B4", "B8"]).reduce(ee.Reducer.min()).eq(0).rename("piso")
    datos = (refl.addBands(indices_desde_reflectancia(refl)).addBands(agua_scl).addBands(piso)
             .updateMask(valido))
    return ee.Image(datos.addBands(valido).addBands(huella).copyProperties(img, ["system:time_start"]))


def coleccion_s2(geo, inicio, fin):
    cs = ee.ImageCollection("GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED")
    return (ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
            .filterBounds(geo["analisis"]).filterDate(inicio, fin)
            .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", NUBOSIDAD_MAX_ESCENA))
            .linkCollection(cs, ["cs_cdf"]))


def mosaico_fecha(col, fecha_txt):
    d = ee.Date(fecha_txt)
    return ee.Image(col.filterDate(d, d.advance(1, "day")).map(preparar_s2).mosaic()).set(
        "system:time_start", d.millis())


def compuesto_mensual(col, fechas_mes):
    mos = ee.ImageCollection([mosaico_fecha(col, f) for f in fechas_mes])
    refl = mos.select(NOMBRES_S2).median()
    piso = refl.select(["verde", "rojo", "nir"]).reduce(ee.Reducer.min()).lte(0).rename("piso")
    return (refl.addBands(indices_desde_reflectancia(refl))
            .addBands(mos.select("agua_scl").mean().gt(0.5).rename("agua_scl")).addBands(piso)
            .addBands(mos.select("valido").max().rename("valido"))
            .addBands(mos.select("huella").max().rename("huella")))


def mascara_agua(img):
    return img.select("ndwi").gt(NDWI_UMBRAL).And(img.select("valido").unmask(0))


def metricas_imagen(img, geo, zona_img=None):
    area = ee.Image.pixelArea()
    valido = img.select("valido").unmask(0)
    agua = img.select("ndwi").gt(NDWI_UMBRAL).unmask(0).And(valido)
    agua_scl = img.select("agua_scl").unmask(0).And(valido)
    ndwi = img.select("ndwi")
    capas = ee.Image.cat([
        area.rename("a_total"), img.select("huella").unmask(0).multiply(area).rename("a_huella"),
        valido.multiply(area).rename("a_valido"), agua.multiply(area).rename("a_agua"),
        agua_scl.multiply(area).rename("a_agua_scl"), agua.And(agua_scl).multiply(area).rename("a_inter"),
        agua.Or(agua_scl).multiply(area).rename("a_union"),
        ndwi.gt(1).Or(ndwi.lt(-1)).unmask(0).rename("n_ndwi_fuera")])
    sumas = _reducir(capas, geo["analisis"], ee.Reducer.sum())
    red = ee.Reducer.percentile([50, 90]).combine(ee.Reducer.count(), sharedInputs=True)
    estad = _reducir(img.select(["ndti", "razon_b04_b03", "rojo", "ndwi", "ndssi", "ndci", "sst", "fnu"])
                     .updateMask(agua), geo["interior"], red)
    piso = _reducir(img.select("piso").updateMask(agua), geo["interior"], ee.Reducer.mean())
    out = sumas.combine(estad).combine(piso)
    if zona_img is not None:
        z = _reducir(img.select("ndti").updateMask(agua).addBands(zona_img), geo["interior"],
                     ee.Reducer.median().group(groupField=1, groupName="zona"))
        out = out.set("zonas_ndti", z.get("groups"))
    return out


def area_agua_s1(geo, d_ini, d_fin):
    s1 = (ee.ImageCollection("COPERNICUS/S1_GRD").filterBounds(geo["analisis"]).filterDate(d_ini, d_fin)
          .filter(ee.Filter.eq("instrumentMode", "IW"))
          .filter(ee.Filter.listContains("transmitterReceiverPolarisation", "VV")))
    vacio = ee.Image.constant(0).toFloat().rename("VV").updateMask(ee.Image.constant(0))
    vv = s1.select("VV").merge(ee.ImageCollection([vacio])).median().focalMedian(30, "circle", "meters")
    res = _reducir(vv.lt(S1_UMBRAL_DB).unmask(0).multiply(ee.Image.pixelArea()).rename("a_agua_s1"),
                   geo["analisis"], ee.Reducer.sum(), escala=max(ESCALA_M, 10))
    return res.set("n_s1", s1.size()).set(
        "s1_plataformas", s1.aggregate_array("platform_number").distinct()).set(
        "s1_orbitas", s1.aggregate_array("relativeOrbitNumber_start").distinct()).set(
        "s1_pases", s1.aggregate_array("orbitProperties_pass").distinct())


def coleccion_lluvia(d0, d1):
    v8 = ee.ImageCollection(LLUVIA_IDS[0]).select("hourlyPrecipRate")
    if V9_INICIO is None:
        return v8.filterDate(d0, d1)
    v9 = ee.ImageCollection(LLUVIA_IDS[1]).select("hourlyPrecipRate")
    corte = ee.Date(V9_INICIO)
    return v8.filterDate(PERIODO_INICIO, corte).filterDate(d0, d1).merge(
        v9.filterDate(corte, "2100-01-01").filterDate(d0, d1))


def lluvia_mm(cuenca, d0, d1, sufijo):
    col = coleccion_lluvia(d0, d1)
    vacio = ee.Image.constant(0).toFloat().rename("hourlyPrecipRate")
    total = col.merge(ee.ImageCollection([vacio])).sum()      # mm/h horario sumado = mm
    r = total.reduceRegion(ee.Reducer.mean(), cuenca, 11132, maxPixels=1e10, tileScale=4)
    return ee.Dictionary({f"lluvia_{sufijo}_mm": r.get("hourlyPrecipRate"), f"lluvia_{sufijo}_horas": col.size()})


def poligono_agua(img, geo):
    agua = mascara_agua(img).selfMask().toInt()
    v = agua.reduceToVectors(geometry=geo["analisis"], scale=ESCALA_M, crs=CRS, geometryType="polygon",
                             eightConnected=True, maxPixels=1e10, tileScale=4)
    v = (v.map(lambda f: f.set("area_m2", f.geometry().area(1)))
          .filter(ee.Filter.gte("area_m2", AREA_MIN_POLIGONO_M2)))
    return v.geometry(1).simplify(ESCALA_M * 1.5).transform("EPSG:4326", 1)


def _get_info(obj, intentos=4):
    for k in range(intentos):
        try:
            return obj.getInfo()
        except Exception as exc:
            if k == intentos - 1:
                raise
            print("  reintento por:", str(exc)[:140]); time.sleep(15 * (k + 1))


def _geojson_limpio(g):
    return {"type": g["type"], "coordinates": g["coordinates"]}


def _zonas(lista):
    out = {"presa": np.nan, "centro": np.nan, "cola": np.nan}
    nombres = {1: "presa", 2: "centro", 3: "cola"}
    for g in (lista if isinstance(lista, list) else []):
        if g.get("zona") in nombres and g.get("median") is not None:
            out[nombres[g["zona"]]] = g["median"]
    return out


def derivar(df):
    g = lambda c: pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)
    out = pd.DataFrame(index=df.index)
    out["cobertura_huella_pct"] = 100 * g("a_huella") / g("a_total")
    out["cobertura_valida_pct"] = 100 * g("a_valido") / g("a_total")
    out["area_agua_km2"] = g("a_agua") / 1e6
    out["area_agua_scl_km2"] = g("a_agua_scl") / 1e6
    out["iou_ndwi_scl"] = g("a_inter") / g("a_union").replace(0, np.nan)
    out["n_ndwi_fuera_rango"] = g("n_ndwi_fuera").fillna(0)
    out["piso_pct"] = 100 * g("piso")
    out["n_pix_agua_interior"] = g("ndti_count")
    for var in ["ndti", "razon_b04_b03", "rojo", "ndwi", "ndssi", "ndci", "sst", "fnu"]:
        out[f"{var}_p50"] = g(f"{var}_p50")
        out[f"{var}_p90"] = g(f"{var}_p90")
    if "zonas_ndti" in df:
        z = df["zonas_ndti"].apply(_zonas).apply(pd.Series)
        for k in ["presa", "centro", "cola"]:
            out[f"ndti_zona_{k}"] = pd.to_numeric(z[k], errors="coerce")
    if "a_agua_s1" in df:
        out["n_escenas_s1"] = g("n_s1")
        out["area_agua_s1_km2"] = np.where(out["n_escenas_s1"] > 0, g("a_agua_s1") / 1e6, np.nan)
        for c in ["s1_plataformas", "s1_orbitas", "s1_pases"]:
            out[c] = df[c].apply(lambda v: ";".join(map(str, v)) if isinstance(v, list) else "")
    for suf, horas in [("7d", 7 * 24), ("mes", None)]:
        if f"lluvia_{suf}_mm" in df:
            out[f"lluvia_{suf}_mm"] = g(f"lluvia_{suf}_mm")
            out[f"lluvia_{suf}_horas"] = g(f"lluvia_{suf}_horas")
    return out


def clasificar(fila):
    # Regla v1.1 (igual que O2): el NIR en 0 es advertencia, no excluye.
    if fila["n_ndwi_fuera_rango"] > 0:
        return "no_valido", "NDWI fuera de [-1, 1]"
    cob = fila["cobertura_valida_pct"]
    if pd.isna(cob) or cob < UMBRAL_PARCIAL:
        return "no_valido", f"cobertura válida < {UMBRAL_PARCIAL} %"
    aviso = ""
    if pd.notna(fila["piso_pct"]) and fila["piso_pct"] > PISO_MAX_PCT:
        aviso = f"advertencia: {fila['piso_pct']:.0f} % del agua con NIR en 0 (no afecta NDTI ni delimitación)"
    if cob >= UMBRAL_VALIDO:
        return "valido", aviso
    return "parcial", "; ".join(x for x in [f"cobertura válida {cob:.0f} %", aviso] if x)


def calidad_lluvia(df):
    # La lluvia se marca incompleta si faltan más del 10 % de las horas esperadas
    if "lluvia_mes_horas" in df:
        esperadas = pd.to_datetime(df["mes"] + "-01").dt.days_in_month * 24
        df["lluvia_completa"] = df["lluvia_mes_horas"] >= 0.9 * esperadas
    if "lluvia_7d_horas" in df:
        df["lluvia_completa"] = df["lluvia_7d_horas"] >= 0.9 * 7 * 24
    return df


OBS, EST, MOD, AUX = "observado", "estimado_no_calibrado", "modelo", "auxiliar"
NOTA_REL = "indicador RELATIVO, sin calibrar"


NOTA_EST = "coeficientes de literatura sin muestras de campo: orden de magnitud"


VARIABLES = [
    # columna, variable, unidad, tipo_dato, fuente, nota
    ("area_agua_km2", "area_agua", "km2", OBS, FUENTE_S2, f"NDWI > {NDWI_UMBRAL}"),
    ("area_agua_s1_km2", "area_agua_s1", "km2", OBS, FUENTE_S1, f"VV < {S1_UMBRAL_DB} dB"),
    ("area_agua_rf_km2", "area_agua_rf", "km2", MOD, FUENTE_S2, "Random Forest, etiquetas JRC"),
    ("cobertura_valida_pct", "cobertura_valida", "%", OBS, FUENTE_S2, "píxeles despejados en el embalse"),
    ("ndti_p50", "ndti_mediana", "adimensional", OBS, FUENTE_S2, NOTA_REL),
    ("ndti_p90", "ndti_p90", "adimensional", OBS, FUENTE_S2, NOTA_REL),
    ("razon_b04_b03_p50", "razon_b04_b03_mediana", "adimensional", OBS, FUENTE_S2, NOTA_REL),
    ("rojo_p50", "b04_mediana", "reflectancia", OBS, FUENTE_S2, "reflectancia de superficie L2A"),
    ("rojo_p90", "b04_p90", "reflectancia", OBS, FUENTE_S2, "reflectancia de superficie L2A"),
    ("ndssi_p50", "ndssi_mediana", "adimensional", OBS, FUENTE_S2, NOTA_REL),
    ("ndci_p50", "ndci_mediana", "adimensional", OBS, FUENTE_S2, NOTA_REL),
    ("ndci_p90", "ndci_p90", "adimensional", OBS, FUENTE_S2, NOTA_REL),
    ("sst_p50", "sst_estimado_mediana", "mg/L", EST, FUENTE_S2, "Nechad et al. (2010); " + NOTA_EST),
    ("sst_p90", "sst_estimado_p90", "mg/L", EST, FUENTE_S2, "Nechad et al. (2010); " + NOTA_EST),
    ("fnu_p50", "turbidez_estimada_mediana", "FNU", EST, FUENTE_S2, "Dogliotti et al. (2015); " + NOTA_EST),
    ("ndti_zona_cola", "ndti_zona_cola", "adimensional", OBS, FUENTE_S2, "tercio más lejano a la presa"),
    ("ndti_zona_centro", "ndti_zona_centro", "adimensional", OBS, FUENTE_S2, "tercio intermedio"),
    ("ndti_zona_presa", "ndti_zona_presa", "adimensional", OBS, FUENTE_S2, "tercio más cercano a la presa"),
    ("ndwi_p50", "ndwi_mediana_agua", "adimensional", OBS, FUENTE_S2, "control de calidad"),
    ("iou_ndwi_scl", "iou_ndwi_scl", "adimensional", OBS, FUENTE_S2, "concordancia NDWI vs SCL=6"),
    ("lluvia_mes_mm", "lluvia_cuenca_mensual", "mm", AUX, FUENTE_LLUVIA, "media en la cuenca aportante"),
    ("lluvia_7d_mm", "lluvia_cuenca_7d", "mm", AUX, FUENTE_LLUVIA, "7 días antes de la imagen"),
]


COLUMNAS = ["embalse", "fecha", "periodo", "variable", "valor", "unidad", "tipo_dato", "fuente",
            "calidad", "cobertura_pct", "n_escenas", "version", "nota"]


def a_formato_largo(df, clave, periodo):
    filas = []
    for _, f in df.iterrows():
        fecha = f"{f['mes']}-01" if periodo == "mensual" else f["fecha"]
        for col, var, uni, tipo, fuente, nota in VARIABLES:
            if col not in df or pd.isna(f[col]):
                continue
            calidad = f["calidad"]
            if var == "area_agua_s1":
                calidad = "valido" if f.get("n_escenas_s1", 0) > 0 else "no_valido"
            if var.startswith("lluvia"):
                calidad = "valido" if bool(f.get("lluvia_completa", True)) else "parcial"
            nc = f.get("nota_calidad", "")
            nc = nc if isinstance(nc, str) and not var.startswith("lluvia") else ""
            nota_final = "; ".join(x for x in [nota, nc] if x)
            filas.append({"embalse": clave, "fecha": fecha, "periodo": periodo, "variable": var,
                          "valor": round(float(f[col]), 6), "unidad": uni, "tipo_dato": tipo, "fuente": fuente,
                          "calidad": calidad,
                          "cobertura_pct": None if pd.isna(f["cobertura_valida_pct"]) else round(float(f["cobertura_valida_pct"]), 1),
                          "n_escenas": int(f.get("n_escenas", f.get("n_granulos", 1)) or 1),
                          "version": VERSION, "nota": nota_final})
    for a in BOSQUE.get(clave, {}).get("alertas_mensuales", []) if periodo == "mensual" else []:
        filas.append({"embalse": clave, "fecha": a["mes"] + "-01", "periodo": "mensual", "variable": "alertas_deforestacion",
                      "valor": a["ha"], "unidad": "ha", "tipo_dato": AUX, "fuente": FUENTE_RADD, "calidad": "valido",
                      "cobertura_pct": None, "n_escenas": None, "version": VERSION,
                      "nota": "alertas de alta confianza en la cuenca aportante"})
    return pd.DataFrame(filas, columns=COLUMNAS)


def preparar_contexto(datos: Path):
    """Dominios y cuencas: se calculan una vez y se guardan en datos/; después se leen."""
    global V9_INICIO
    try:
        t = _get_info(ee.ImageCollection(LLUVIA_IDS[1]).aggregate_min("system:time_start"))
        V9_INICIO = datetime.fromtimestamp(t / 1000, tz=timezone.utc).strftime("%Y-%m-%d") if t else None
    except Exception:
        V9_INICIO = None
    for clave, cfg in EMBALSES.items():
        ruta_dom = datos / f"dominio_{clave}.geojson"
        if ruta_dom.exists():
            DOMINIOS[clave] = json.loads(ruta_dom.read_text(encoding="utf-8"))["features"][0]
        else:
            _, dom_calc = construir_dominio(clave)
            geom = _geojson_limpio(_get_info(dom_calc))
            a = _get_info(ee.Geometry(geom, "EPSG:4326", False).area(1)) / 1e6
            DOMINIOS[clave] = {"type": "Feature", "geometry": geom, "properties": {
                "embalse": clave, "nombre": cfg["nombre"], "variable": "dominio_referencia", "area_km2": round(a, 3),
                "unidad": "km2", "tipo_dato": "observado", "fuente": FUENTE_JRC + "/YearlyHistory", "version": VERSION}}
            ruta_dom.write_text(json.dumps({"type": "FeatureCollection", "features": [DOMINIOS[clave]]}), encoding="utf-8")
        dominio = ee.Geometry(DOMINIOS[clave]["geometry"], "EPSG:4326", False)
        GEOS[clave] = {"dominio": dominio, "analisis": dominio.buffer(BUFFER_DOMINIO_M, 5),
                       "interior": dominio.buffer(-BUFFER_INTERIOR_M, 5)}

        ruta_cu = datos / f"cuenca_{clave}.geojson"
        if ruta_cu.exists():
            feat = json.loads(ruta_cu.read_text(encoding="utf-8"))["features"][0]
        else:
            feat = delinear_cuenca(clave, dominio)
            ruta_cu.write_text(json.dumps({"type": "FeatureCollection", "features": [feat]}), encoding="utf-8")
        CUENCAS[clave] = {"geom": ee.Geometry(feat["geometry"], "EPSG:4326", False), "feature": feat,
                          "area_km2": feat["properties"]["area_km2"]}

        if cfg["presa"]:
            pt = ee.Geometry.Point([cfg["presa"][1], cfg["presa"][0]])
            dist = ee.FeatureCollection([ee.Feature(pt)]).distance(80000).rename("dist")
            q = _get_info(_reducir(dist, GEOS[clave]["interior"], ee.Reducer.percentile([33, 67]), escala=30))
            t1, t2 = q["dist_p33"], q["dist_p67"]
            ZONAS[clave] = {"img": (ee.Image(0).where(dist.lt(t1), 1).where(dist.gte(t1).And(dist.lt(t2)), 2)
                                    .where(dist.gte(t2), 3).rename("zona").clip(GEOS[clave]["interior"]).selfMask()),
                            "cortes_m": [round(t1), round(t2)]}


def delinear_cuenca(clave, dominio):
    cfg = EMBALSES[clave]
    caja = ee.Geometry.Rectangle(cfg["caja_cuenca"], "EPSG:4326", False)
    hb = ee.FeatureCollection(f"WWF/HydroSHEDS/v1/Basins/hybas_{HYBAS_NIVEL}").filterBounds(caja)
    tabla = _get_info(hb.reduceColumns(ee.Reducer.toList(4), ["HYBAS_ID", "NEXT_DOWN", "UP_AREA", "SUB_AREA"]).get("list"))
    salida = _get_info(ee.Feature(hb.filterBounds(dominio).sort("UP_AREA", False).first()).get("HYBAS_ID"))
    hijos = defaultdict(list)
    for hid, nd, up, sub in tabla:
        hijos[nd].append(hid)
    sel, pila = {salida}, [salida]
    while pila:
        for h in hijos.get(pila.pop(), []):
            if h not in sel:
                sel.add(h); pila.append(h)
    area_sum = sum(sub for hid, _, _, sub in tabla if hid in sel)
    up_area = next(up for hid, _, up, _ in tabla if hid == salida)
    geom = _geojson_limpio(_get_info(hb.filter(ee.Filter.inList("HYBAS_ID", list(sel))).union(100).geometry().simplify(150)))
    return {"type": "Feature", "geometry": geom, "properties": {
        "embalse": clave, "variable": "cuenca_aportante", "area_km2": round(area_sum, 1),
        "area_drenada_publicada_km2": up_area, "n_subcuencas": len(sel),
        "fuente": f"HydroSHEDS HydroBASINS nivel {HYBAS_NIVEL} · GEE WWF/HydroSHEDS/v1/Basins", "version": VERSION}}


def inventario(clave):
    col = coleccion_s2(GEOS[clave], PERIODO_INICIO, PERIODO_FIN)
    filas = _get_info(col.reduceColumns(ee.Reducer.toList(6), [
        "system:index", "system:time_start", "MGRS_TILE", "PROCESSING_BASELINE",
        "CLOUDY_PIXEL_PERCENTAGE", "SPACECRAFT_NAME"]).get("list"))
    df = pd.DataFrame(filas, columns=["granulo", "t", "tesela", "baseline", "nubosidad_escena_pct", "satelite"])
    df["fecha"] = pd.to_datetime(df["t"], unit="ms", utc=True).dt.strftime("%Y-%m-%d")
    inv = (df.groupby("fecha").agg(
        n_granulos=("granulo", "size"), granulos=("granulo", lambda s: ";".join(sorted(s))),
        teselas=("tesela", lambda s: ";".join(sorted(set(s)))),
        baseline=("baseline", lambda s: ";".join(sorted(set(map(str, s))))),
        satelite=("satelite", lambda s: ";".join(sorted(set(s)))),
        nubosidad_escena_pct=("nubosidad_escena_pct", "mean")).reset_index())
    inv.insert(0, "embalse", clave)
    COLS[clave], INVENTARIOS[clave] = col, inv
    return inv


def fechas_del_mes(clave, mes):
    inv = INVENTARIOS[clave]
    return inv.loc[inv.fecha.str[:7] == mes, "fecha"].tolist()


def metricas_diarias(clave, fechas, bloque=10):
    geo, col, zona, cu = GEOS[clave], COLS[clave], ZONAS.get(clave, {}).get("img"), CUENCAS[clave]["geom"]
    filas = []
    for i in range(0, len(fechas), bloque):
        feats = []
        for f in fechas[i:i + bloque]:
            d = ee.Date(f)
            props = metricas_imagen(mosaico_fecha(col, f), geo, zona).combine(lluvia_mm(cu, d.advance(-7, "day"), d, "7d"))
            feats.append(ee.Feature(None, props).set("fecha", f))
        filas += [x["properties"] for x in _get_info(ee.FeatureCollection(feats))["features"]]
        print(f"  {clave}: {min(i + bloque, len(fechas))}/{len(fechas)} imágenes", flush=True)
    if not filas:
        return pd.DataFrame()
    crudo = pd.DataFrame(filas)
    d = pd.concat([crudo[["fecha"]], derivar(crudo)], axis=1)
    d = INVENTARIOS[clave].merge(d, on="fecha", how="inner")
    d[["calidad", "nota_calidad"]] = d.apply(lambda f: pd.Series(clasificar(f)), axis=1)
    return calidad_lluvia(d)


def metricas_mensuales(clave, meses, bloque=3):
    geo, col, zona, cu = GEOS[clave], COLS[clave], ZONAS.get(clave, {}).get("img"), CUENCAS[clave]["geom"]
    filas = []
    for i in range(0, len(meses), bloque):
        feats = []
        for mes in meses[i:i + bloque]:
            fm = fechas_del_mes(clave, mes)
            d0 = ee.Date(mes + "-01"); d1 = d0.advance(1, "month")
            props = (metricas_imagen(compuesto_mensual(col, fm), geo, zona)
                     .combine(area_agua_s1(geo, d0, d1)).combine(lluvia_mm(cu, d0, d1, "mes")))
            feats.append(ee.Feature(None, props).set({"mes": mes, "n_escenas": len(fm)}))
        filas += [x["properties"] for x in _get_info(ee.FeatureCollection(feats))["features"]]
        print(f"  {clave}: {min(i + bloque, len(meses))}/{len(meses)} meses", flush=True)
    if not filas:
        return pd.DataFrame()
    crudo = pd.DataFrame(filas)
    m = pd.concat([crudo[["mes", "n_escenas"]], derivar(crudo)], axis=1)
    m[["calidad", "nota_calidad"]] = m.apply(lambda f: pd.Series(clasificar(f)), axis=1)
    m.insert(0, "embalse", clave)
    return calidad_lluvia(m)


def etiquetas_rf(clave):
    """Etiquetas de referencia independientes de la imagen del mes.

    agua    = interior del dominio (agua todos los años 2017-2021 en JRC YearlyHistory, menos 40 m de borde)
    no agua = anillo entre RF_ANILLO_M[0] y RF_ANILLO_M[1] alrededor del embalse con ocurrencia JRC = 0 %
    Así ambas clases quedan bien representadas aunque la ocurrencia JRC del embalse sea baja
    (agua oscura en cañón, como en Amaní).
    """
    geo = GEOS[clave]
    occ = ee.Image("JRC/GSW1_4/GlobalSurfaceWater").select("occurrence").unmask(0)
    fc = lambda g: ee.FeatureCollection([ee.Feature(g)])
    agua = ee.Image(0).paint(fc(geo["interior"]), 1)
    externa = ee.Image(0).paint(fc(geo["dominio"].buffer(RF_ANILLO_M[1])), 1)
    cerca = ee.Image(0).paint(fc(geo["dominio"].buffer(RF_ANILLO_M[0])), 1)
    tierra = externa.And(cerca.Not()).And(occ.eq(0))
    et = ee.Image(2).where(tierra, 0).where(agua, 1).rename("clase").toInt()
    return et.updateMask(et.neq(2)), geo["dominio"].buffer(RF_ANILLO_M[1])


def _meses_repartidos(meses, n):
    if len(meses) <= n:
        return list(meses)
    idx = np.unique(np.round(np.linspace(0, len(meses) - 1, n)).astype(int))
    return [meses[i] for i in idx]


def _metricas_clf(clf, prueba):
    mc = prueba.classify(clf).errorMatrix("clase", "classification", [0, 1])
    return ee.Dictionary({"matriz": mc.array(), "exactitud": mc.accuracy(), "kappa": mc.kappa(),
                          "productor": mc.producersAccuracy(), "usuario": mc.consumersAccuracy(),
                          "n_prueba": prueba.size()})


def entrenar_rf(clave, mensual):
    """Random Forest de agua/no agua con validación en MESES NO VISTOS.

    1. Se eligen hasta RF_MESES_ENTRENAMIENTO meses válidos repartidos en todo el registro
       (no solo los últimos: el estado del agua y del sensor cambia entre temporadas).
    2. En cada mes se toma el mismo número de píxeles por clase (muestreo estratificado balanceado).
    3. Validación: uno de cada tres meses se deja fuera; el modelo se entrena con los demás y se
       evalúa en esos meses no vistos. 4. El modelo final se entrena con todos los meses.
    """
    etiqueta, zona_rf = etiquetas_rf(clave)
    validos = mensual[mensual.calidad == "valido"].mes.tolist()
    meses_ent = _meses_repartidos(validos, RF_MESES_ENTRENAMIENTO)
    n_mes = max(40, RF_MUESTRAS_CLASE // max(len(meses_ent), 1))
    muestras = []
    for k, mes in enumerate(meses_ent):
        comp = compuesto_mensual(COLS[clave], fechas_del_mes(clave, mes))
        s = comp.select(RF_BANDAS).addBands(etiqueta).stratifiedSample(
            numPoints=n_mes, classBand="clase", classValues=[0, 1], classPoints=[n_mes, n_mes],
            region=zona_rf, scale=ESCALA_M, seed=RF_SEMILLA + k, tileScale=4, geometries=False)
        grupo = k % 3
        muestras.append(s.map(lambda f: f.set("grupo_mes", grupo)))   # map se traza al llamarlo
    todas = ee.FeatureCollection(muestras).flatten()
    if len(meses_ent) >= 3:
        ent, prueba = todas.filter(ee.Filter.neq("grupo_mes", 2)), todas.filter(ee.Filter.eq("grupo_mes", 2))
        meses_prueba = [m for k, m in enumerate(meses_ent) if k % 3 == 2]
        validacion = "meses no vistos: 1 de cada 3 meses de entrenamiento se reservó para la prueba"
    else:
        todas = todas.randomColumn("aleatorio", RF_SEMILLA)
        ent, prueba = todas.filter(ee.Filter.lt("aleatorio", 0.7)), todas.filter(ee.Filter.gte("aleatorio", 0.7))
        meses_prueba = []
        validacion = "partición aleatoria 70/30 (menos de 3 meses válidos)"
    rf = lambda: ee.Classifier.smileRandomForest(numberOfTrees=RF_ARBOLES, seed=RF_SEMILLA)
    clf_val = rf().train(ent, "clase", RF_BANDAS)
    clf = rf().train(todas, "clase", RF_BANDAS)
    res = _get_info(_metricas_clf(clf_val, prueba).combine(ee.Dictionary({
        "n_entrenamiento": ent.size(), "n_total": todas.size(),
        "n_agua": todas.filter(ee.Filter.eq("clase", 1)).size(),
        "n_no_agua": todas.filter(ee.Filter.eq("clase", 0)).size(),
        "importancia": ee.Dictionary(clf.explain()).get("importance")})))
    imp = res["importancia"] or {}
    tot = sum(imp.values()) or 1
    prod, usu = res["productor"], res["usuario"]
    info = {"modelo": f"Random Forest ({RF_ARBOLES} árboles)", "metodo_version": RF_VERSION,
            "variables": RF_BANDAS, "meses_entrenamiento": meses_ent, "meses_prueba": meses_prueba,
            "etiquetas": (f"agua = interior del dominio JRC 2017-2021 (−{BUFFER_INTERIOR_M} m); no agua = anillo "
                          f"{RF_ANILLO_M[0]}-{RF_ANILLO_M[1]} m con ocurrencia JRC 0 %"),
            "muestras_por_clase_y_mes": n_mes, "n_agua": res["n_agua"], "n_no_agua": res["n_no_agua"],
            "n_entrenamiento": res["n_entrenamiento"], "n_prueba": res["n_prueba"], "validacion": validacion,
            "exactitud_global": round(res["exactitud"], 4), "kappa": round(res["kappa"], 4),
            "exactitud_productor": {"no_agua": round(prod[0][0], 4), "agua": round(prod[1][0], 4)},
            "exactitud_usuario": {"no_agua": round(usu[0][0], 4), "agua": round(usu[0][1], 4)},
            "matriz_confusion": res["matriz"],
            "importancia_relativa": {k: round(v / tot, 4) for k, v in sorted(imp.items(), key=lambda x: -x[1])},
            "limitacion": ("las muestras de prueba vienen de meses no vistos pero del mismo embalse; "
                           "píxeles vecinos se parecen, así que la exactitud sigue siendo optimista"),
            "entrenado_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    return clf, info


def criterio_rf(info, mensual):
    """Control de cordura: el área del clasificador debe coincidir con la del NDWI."""
    v = mensual.query("calidad == 'valido'")
    iou = float(v.iou_rf_ndwi.median()) if v.iou_rf_ndwi.notna().any() else None
    info["iou_rf_ndwi_mediana"] = round(iou, 4) if iou is not None else None
    info["area_rf_mediana_km2"] = round(float(v.area_agua_rf_km2.median()), 3) if v.area_agua_rf_km2.notna().any() else None
    info["area_ndwi_mediana_km2"] = round(float(v.area_agua_km2.median()), 3) if len(v) else None
    info["estado"] = "aceptado" if iou is not None and iou >= RF_IOU_MIN else "revisar"
    info["criterio"] = f"aceptado si la IoU mediana RF–NDWI en meses válidos es ≥ {RF_IOU_MIN}"
    return info


def aplicar_rf(clave, clf, meses):
    filas = []
    for i in range(0, len(meses), 4):
        feats = []
        for mes in meses[i:i + 4]:
            comp = compuesto_mensual(COLS[clave], fechas_del_mes(clave, mes))
            valido = comp.select("valido").unmask(0)
            rf = comp.select(RF_BANDAS).classify(clf).eq(1).unmask(0).And(valido)
            nd = mascara_agua(comp).unmask(0)
            a = ee.Image.pixelArea()
            s = _reducir(ee.Image.cat([rf.multiply(a).rename("a_rf"), rf.And(nd).multiply(a).rename("a_i"),
                                       rf.Or(nd).multiply(a).rename("a_u")]), GEOS[clave]["analisis"], ee.Reducer.sum())
            feats.append(ee.Feature(None, s).set("mes", mes))
        filas += [x["properties"] for x in _get_info(ee.FeatureCollection(feats))["features"]]
    if not filas:
        return pd.DataFrame(columns=["mes", "area_agua_rf_km2", "iou_rf_ndwi"])
    df = pd.DataFrame(filas)
    df["area_agua_rf_km2"] = df.a_rf / 1e6
    df["iou_rf_ndwi"] = df.a_i / df.a_u.replace(0, np.nan)
    return df[["mes", "area_agua_rf_km2", "iou_rf_ndwi"]]


def _codigo_radd(d):
    return (d.year - 2000) * 1000 + d.timetuple().tm_yday


def perdida_bosque(clave):
    cu = CUENCAS[clave]["geom"]
    ha = ee.Image.pixelArea().divide(1e4)
    gfc = ee.Image(HANSEN_ID)
    bosque2000 = gfc.select("treecover2000").gte(BOSQUE_COBERTURA_MIN)
    perdida = gfc.select("loss").And(bosque2000)
    r = _get_info(ha.updateMask(perdida).addBands(gfc.select("lossyear")).reduceRegion(
        ee.Reducer.sum().group(groupField=1, groupName="anio"), cu, 30, maxPixels=1e13, tileScale=8))
    b0 = _get_info(ha.updateMask(bosque2000).reduceRegion(ee.Reducer.sum(), cu, 30, maxPixels=1e13, tileScale=8))
    return {"bosque_2000_ha": round(list(b0.values())[0], 1),
            "perdida_anual": [{"anio": 2000 + int(g["anio"]), "ha": round(g["sum"], 1)}
                              for g in r["groups"] if g["anio"] and g["anio"] > 0]}


def _indice_mes_radd(fecha):
    """Banda Date de RADD (yyDOY, p. ej. 24032 = 1 feb 2024) → índice de mes año·12 + (mes − 1)."""
    f = fecha.toFloat()
    anio = f.divide(1000).floor()
    doy = f.mod(1000)
    bisiesto = anio.mod(4).eq(0)
    mes0 = ee.Image(0)
    for i, corte in enumerate([31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334]):
        mes0 = mes0.add(doy.gt(bisiesto.multiply(1 if i >= 1 else 0).add(corte)))
    return anio.add(2000).multiply(12).add(mes0).toInt().rename("idx")


def alertas_radd(clave, meses):
    """Hectáreas de alertas RADD de alta confianza (Alert = 3) por mes en la cuenca.

    Una sola reducción agrupada por mes: pedir un mes por consulta hace que Earth Engine
    rechace la tarea ("Too many concurrent aggregations") en cuencas grandes como Betania.
    """
    if not meses:
        return []
    cu = CUENCAS[clave]["geom"]
    ha = ee.Image.pixelArea().divide(1e4).rename("ha")
    col = (ee.ImageCollection(RADD_ID).filterMetadata("layer", "contains", "alert")
           .filterMetadata("geography", "equals", "sa"))
    img = ee.Image(col.sort("system:time_end", False).first())
    alerta, fecha = img.select("Alert"), img.select("Date")
    d0 = pd.Timestamp(meses[0] + "-01"); d1 = pd.Timestamp(meses[-1] + "-01") + pd.offsets.MonthBegin(1)
    msk = alerta.eq(3).And(fecha.gte(_codigo_radd(d0))).And(fecha.lt(_codigo_radd(d1)))
    capa = ha.addBands(_indice_mes_radd(fecha)).updateMask(msk)
    r = _get_info(capa.reduceRegion(ee.Reducer.sum().group(groupField=1, groupName="idx"), cu, 30,
                                    maxPixels=1e13, tileScale=16))
    por_mes = {int(g["idx"]): g["sum"] for g in (r.get("groups") or [])}
    idx = lambda m: int(m[:4]) * 12 + int(m[5:7]) - 1
    return [{"mes": m, "ha": round(por_mes.get(idx(m), 0.0) or 0.0, 2)} for m in meses]


def poligono_mes(clave, fila):
    comp = compuesto_mensual(COLS[clave], fechas_del_mes(clave, fila.mes))
    geom = _get_info(poligono_agua(comp, GEOS[clave]))
    if not geom or not geom.get("coordinates"):
        return None
    return {"type": "Feature", "geometry": _geojson_limpio(geom), "properties": {
        "embalse": clave, "fecha": f"{fila.mes}-01", "periodo": "mensual", "variable": "espejo_agua",
        "valor": round(float(fila.area_agua_km2), 4), "unidad": "km2", "tipo_dato": TIPO_DATO,
        "fuente": FUENTE_S2, "metodo": f"NDWI > {NDWI_UMBRAL} sobre compuesto mensual, {ESCALA_M} m",
        "calidad": fila.calidad, "cobertura_pct": round(float(fila.cobertura_valida_pct), 1),
        "n_escenas": int(fila.n_escenas), "version": VERSION}}


def calcular_leyendas(mensual_ref):
    v = mensual_ref.query("calidad == 'valido'")
    def rg(lo, hi, m=0.0):
        return float(np.nanmin(v[lo]) - m), float(np.nanmax(v[hi]) + m)
    L = {"ndwi": {"min": -1, "max": 1, "paleta": ["#8c510a", "#f6e8c3", "#c7eae5", "#01665e"], "etiqueta": "NDWI"}}
    lo, hi = rg("ndti_p50", "ndti_p90", 0.08)
    L["ndti"] = {"min": round(lo, 3), "max": round(hi, 3), "paleta": ["#ffffd4", "#fed98e", "#fe9929", "#d95f0e", "#993404"], "etiqueta": "NDTI (relativo, sin calibrar)"}
    lo, hi = rg("ndci_p50", "ndci_p90", 0.05)
    L["ndci"] = {"min": round(lo, 3), "max": round(hi, 3), "paleta": ["#f7fcf5", "#c7e9c0", "#74c476", "#238b45", "#00441b"], "etiqueta": "NDCI (relativo)"}
    lo, hi = rg("sst_p50", "sst_p90")
    L["sst"] = {"min": round(max(lo * 0.7, 0), 2), "max": round(hi * 1.3, 2), "paleta": ["#fff7ec", "#fdd49e", "#fc8d59", "#d7301f", "#7f0000"], "etiqueta": "SST estimado (mg/L, sin calibrar)"}
    L["rf"] = {"min": 0, "max": 1, "paleta": ["#d9d9d9", "#08519c"], "etiqueta": "Clasificador: agua"}
    return L


def limites(clave):
    coords = _get_info(GEOS[clave]["analisis"].bounds(1, "EPSG:4326").coordinates())[0]
    lons, lats = [c[0] for c in coords], [c[1] for c in coords]
    return [[min(lats), min(lons)], [max(lats), max(lons)]]


def capas_mes(clave, mes, leyendas, clf, carpeta: Path, dims=1024):
    geo = GEOS[clave]
    rect = geo["analisis"].bounds(1, "EPSG:4326")
    comp = compuesto_mensual(COLS[clave], fechas_del_mes(clave, mes)).clip(geo["analisis"])
    agua = mascara_agua(comp)
    L = leyendas
    vis = {
        "rgb": comp.visualize(bands=["rojo", "verde", "azul"], min=0, max=0.12, gamma=1.3),
        "ndwi": comp.select("ndwi").visualize(min=-1, max=1, palette=L["ndwi"]["paleta"]),
        "ndti": comp.select("ndti").updateMask(agua).visualize(min=L["ndti"]["min"], max=L["ndti"]["max"], palette=L["ndti"]["paleta"]),
        "ndci": comp.select("ndci").updateMask(agua).visualize(min=L["ndci"]["min"], max=L["ndci"]["max"], palette=L["ndci"]["paleta"]),
        "sst": comp.select("sst").updateMask(agua).visualize(min=L["sst"]["min"], max=L["sst"]["max"], palette=L["sst"]["paleta"]),
    }
    if clf is not None:
        vis["rf"] = (comp.select(RF_BANDAS).classify(clf).updateMask(comp.select("valido").unmask(0))
                     .visualize(min=0, max=1, palette=L["rf"]["paleta"]))
    salida = []
    carpeta.mkdir(parents=True, exist_ok=True)
    for tipo, img in vis.items():
        ruta = carpeta / f"{mes}_{tipo}.png"
        url = img.getThumbURL({"region": rect, "dimensions": dims, "format": "png", "crs": "EPSG:4326"})
        for k in range(3):
            try:
                r = requests.get(url, timeout=300); r.raise_for_status(); ruta.write_bytes(r.content)
                salida.append({"mes": mes, "tipo": tipo, "archivo": str(ruta)}); break
            except Exception as exc:
                print("  reintento capa", ruta.name, str(exc)[:80], flush=True); time.sleep(10)
    return salida
