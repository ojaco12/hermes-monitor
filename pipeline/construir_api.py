"""HERMES 64400 · Constructor de la API estática v1 (contrato de datos dashboard ↔ app móvil).

Uso:
    python construir_api.py <paquete_dashboard.json> <carpeta_salida> [--generado AAAA-MM-DDTHH:MM:SSZ]

Escribe el árbol  <salida>/api/v1/  con archivos JSON/CSV/GeoJSON/PNG que el dashboard
web y la app móvil leen por HTTP (GitHub Pages). El mismo módulo lo usa el proceso
automático diario (Paso 3); aquí se alimenta con los resultados reales O2-v1.1.

Reglas del contrato (ver CONTRATO_API_HERMES_v1):
  * Fechas ISO 8601: 'AAAA-MM-DD' para observaciones, UTC con 'Z' para marcas de proceso.
  * Geometrías GeoJSON RFC 7946 en EPSG:4326 (lon, lat).
  * Valores ausentes = null (nunca -9999 en JSON).
  * Registros de series en formato largo (plantilla HERMES acordada en O2).
"""
from __future__ import annotations

import base64
import csv
import json
import math
import statistics
import sys
from datetime import date, datetime, timezone
from pathlib import Path

ESQUEMA = "hermes-api/v1"
VERSION_API = "1.0.0"

# ---------------------------------------------------------------- catálogo de variables
# estado: 'disponible' = ya se publica; 'en_desarrollo' = se agrega en el cuaderno O3.
VARIABLES = [
    # --- Sedimento / turbidez (índices relativos: observado, sin unidades físicas)
    dict(id="ndti_mediana", nombre="NDTI (mediana en agua)", grupo="sedimento", unidad="adimensional",
         tipo_dato="observado", estado="disponible", sentido_alerta="alto",
         formula="(B04 − B03) / (B04 + B03)", referencia="Lacaux et al. (2007)",
         simple="Compara el rojo con el verde del agua. Más alto (menos negativo) = agua más turbia."),
    dict(id="ndti_p90", nombre="NDTI (percentil 90)", grupo="sedimento", unidad="adimensional",
         tipo_dato="observado", estado="disponible", sentido_alerta=None,
         formula="P90 de (B04 − B03) / (B04 + B03)", referencia="Lacaux et al. (2007)",
         simple="Valor de NDTI de las zonas más turbias del embalse (el 10 % superior)."),
    dict(id="razon_b04_b03_mediana", nombre="Razón rojo/verde", grupo="sedimento", unidad="adimensional",
         tipo_dato="observado", estado="disponible", sentido_alerta=None,
         formula="B04 / B03", referencia="Doxaran et al. (2002)",
         simple="Cuántas veces refleja el agua el rojo frente al verde; sube con sedimento en suspensión."),
    dict(id="b04_mediana", nombre="Reflectancia roja (mediana)", grupo="sedimento", unidad="reflectancia",
         tipo_dato="observado", estado="disponible", sentido_alerta=None,
         formula="ρ(B04, 665 nm) de superficie", referencia="Nechad et al. (2010)",
         simple="Brillo del agua en el rojo; el sedimento la hace más brillante."),
    dict(id="b04_p90", nombre="Reflectancia roja (P90)", grupo="sedimento", unidad="reflectancia",
         tipo_dato="observado", estado="disponible", sentido_alerta=None,
         formula="P90 de ρ(B04)", referencia="Nechad et al. (2010)",
         simple="Brillo rojo de las zonas más turbias."),
    dict(id="sst_estimado_mediana", nombre="Sólidos suspendidos estimados", grupo="sedimento", unidad="mg/L",
         tipo_dato="estimado_no_calibrado", estado="disponible", sentido_alerta=None,
         formula="SPM = A·ρw / (1 − ρw/C) + B · A = 355,85 mg/L, B = 1,74 mg/L, C = 0,1728 (665 nm)",
         referencia="Nechad et al. (2010)",
         simple="Orden de magnitud de sedimento en mg/L con coeficientes de literatura; NO calibrado en Amaní."),
    dict(id="turbidez_estimada_mediana", nombre="Turbidez estimada", grupo="sedimento", unidad="FNU",
         tipo_dato="estimado_no_calibrado", estado="disponible", sentido_alerta=None,
         formula="T = A·ρw / (1 − ρw/C) · rojo A = 228,1, C = 0,1641; NIR (B8A) A = 3078,9, C = 0,2112; mezcla 0,05–0,07",
         referencia="Dogliotti et al. (2015)",
         simple="Turbidez aproximada en FNU con coeficientes de literatura; NO calibrada en Amaní."),
    dict(id="ndssi_mediana", nombre="NDSSI", grupo="sedimento", unidad="adimensional",
         tipo_dato="observado", estado="disponible", sentido_alerta=None,
         formula="(B02 − B08) / (B02 + B08)", referencia="Hossain et al. (2010)",
         simple="Índice alterno de sedimento: con más sedimento baja (el agua deja de ser 'azul')."),
    # --- Agua
    dict(id="area_agua", nombre="Espejo de agua (óptico)", grupo="agua", unidad="km2",
         tipo_dato="observado", estado="disponible", sentido_alerta="bajo",
         formula="Σ píxeles con NDWI > 0 dentro del dominio", referencia="McFeeters (1996)",
         simple="Superficie del embalse cubierta por agua vista por Sentinel-2."),
    dict(id="area_agua_s1", nombre="Espejo de agua (radar)", grupo="agua", unidad="km2",
         tipo_dato="observado", estado="disponible", sentido_alerta="bajo",
         formula="Σ píxeles con VV < −18 dB dentro del dominio", referencia="Twele et al. (2016)",
         simple="Misma superficie medida por radar, que ve a través de las nubes."),
    dict(id="area_agua_rf", nombre="Espejo de agua (clasificador)", grupo="agua", unidad="km2",
         tipo_dato="modelo", estado="disponible", sentido_alerta=None,
         formula="Random Forest (8 variables ópticas S2) entrenado con etiquetas JRC GSW", referencia="Breiman (2001); Pekel et al. (2016)",
         simple="Superficie de agua según un clasificador entrenado; no depende de un umbral fijo."),
    dict(id="ndwi_mediana_agua", nombre="NDWI (mediana en agua)", grupo="agua", unidad="adimensional",
         tipo_dato="observado", estado="disponible", sentido_alerta=None,
         formula="(B03 − B08) / (B03 + B08)", referencia="McFeeters (1996)",
         simple="Qué tan 'agua' se ve el píxel; > 0 es agua."),
    # --- Calidad
    dict(id="cobertura_valida", nombre="Cobertura válida", grupo="calidad", unidad="%",
         tipo_dato="observado", estado="disponible", sentido_alerta=None,
         formula="píxeles despejados / píxeles del dominio × 100", referencia="Pasquarella et al. (2023)",
         simple="Porcentaje del embalse que se ve sin nubes ni sombras."),
    dict(id="iou_ndwi_scl", nombre="Concordancia NDWI–SCL", grupo="calidad", unidad="adimensional",
         tipo_dato="observado", estado="disponible", sentido_alerta=None,
         formula="|A∩B| / |A∪B|", referencia="Jaccard (1912)",
         simple="Cuánto coinciden dos máscaras de agua (1 = idénticas)."),
    # --- Algas
    dict(id="ndci_mediana", nombre="NDCI (clorofila)", grupo="algas", unidad="adimensional",
         tipo_dato="observado", estado="disponible", sentido_alerta="alto",
         formula="(B05 − B04) / (B05 + B04)", referencia="Mishra y Mishra (2012)",
         simple="Indicador relativo de clorofila-a: valores altos sugieren crecimiento de algas."),
    # --- Clima / cuenca
    dict(id="lluvia_cuenca_7d", nombre="Lluvia acumulada 7 días (cuenca)", grupo="clima", unidad="mm",
         tipo_dato="auxiliar", estado="disponible", sentido_alerta="alto",
         formula="Σ precipitación horaria GSMaP media en la cuenca, 7 días previos", referencia="Kubota et al. (2020)",
         simple="Cuánto llovió en la cuenca la semana antes de la imagen."),
    dict(id="lluvia_cuenca_mensual", nombre="Lluvia del mes (cuenca)", grupo="clima", unidad="mm",
         tipo_dato="auxiliar", estado="disponible", sentido_alerta="alto",
         formula="Σ precipitación horaria GSMaP media en la cuenca, mes calendario", referencia="Kubota et al. (2020)",
         simple="Cuánto llovió en la cuenca durante el mes."),
    dict(id="ndti_zona_cola", nombre="NDTI · cola del embalse", grupo="sedimento", unidad="adimensional",
         tipo_dato="observado", estado="disponible", sentido_alerta=None,
         formula="mediana del NDTI en el tercio más lejano a la presa", referencia="Lacaux et al. (2007)",
         simple="Turbidez en la zona donde entra el río."),
    dict(id="ndti_zona_centro", nombre="NDTI · centro del embalse", grupo="sedimento", unidad="adimensional",
         tipo_dato="observado", estado="disponible", sentido_alerta=None,
         formula="mediana del NDTI en el tercio intermedio", referencia="Lacaux et al. (2007)",
         simple="Turbidez en la parte media del embalse."),
    dict(id="ndti_zona_presa", nombre="NDTI · zona de presa", grupo="sedimento", unidad="adimensional",
         tipo_dato="observado", estado="disponible", sentido_alerta=None,
         formula="mediana del NDTI en el tercio más cercano a la presa", referencia="Lacaux et al. (2007)",
         simple="Turbidez cerca de la presa y la toma de agua."),
    dict(id="perdida_bosque_cuenca", nombre="Pérdida de bosque en la cuenca", grupo="cuenca", unidad="ha",
         tipo_dato="auxiliar", estado="disponible", sentido_alerta=None,
         formula="Σ píxeles con pérdida en el año (Global Forest Change)", referencia="Hansen et al. (2013)",
         simple="Hectáreas de bosque perdidas por año aguas arriba: más suelo expuesto, más sedimento."),
    dict(id="alertas_deforestacion", nombre="Alertas de deforestación (radar)", grupo="cuenca", unidad="ha",
         tipo_dato="auxiliar", estado="disponible", sentido_alerta="alto",
         formula="Σ alertas RADD de alta confianza en la cuenca durante el mes", referencia="Reiche et al. (2021)",
         simple="Áreas de bosque recién taladas detectadas por radar (casi en tiempo real)."),
]
VAR = {v["id"]: v for v in VARIABLES}

# Detección de anomalías: z robusto modificado (Iglewicz y Hoaglin, 1993)
Z_ATENCION = 2.0   # criterio operativo
Z_ALERTA = 3.5     # umbral recomendado por Iglewicz y Hoaglin
N_MIN_REFERENCIA = 10


def _r(x, nd=6):
    if x is None:
        return None
    try:
        if isinstance(x, float) and (math.isnan(x) or math.isinf(x)):
            return None
    except TypeError:
        return None
    return round(float(x), nd)


def _redondear_geom(g, nd=5):
    def rec(c):
        if isinstance(c, (int, float)):
            return round(c, nd)
        return [rec(x) for x in c]
    return dict(type=g["type"], coordinates=rec(g["coordinates"]))


def _escribir_json(ruta: Path, obj) -> int:
    ruta.parent.mkdir(parents=True, exist_ok=True)
    txt = json.dumps(obj, ensure_ascii=False, separators=(",", ":"))
    ruta.write_text(txt, encoding="utf-8")
    return len(txt.encode())


def _escribir_csv(ruta: Path, registros: list[dict], campos: list[str]):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with ruta.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=campos, extrasaction="ignore")
        w.writeheader()
        for r in registros:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in campos})


CAMPOS_SERIE = ["embalse", "fecha", "periodo", "variable", "valor", "unidad", "tipo_dato", "fuente",
                "calidad", "cobertura_pct", "n_escenas", "version", "nota"]


def z_robusto(valores: list[float]):
    """Devuelve (mediana, MAD) o None si no hay datos suficientes."""
    v = [x for x in valores if x is not None]
    if len(v) < N_MIN_REFERENCIA:
        return None
    med = statistics.median(v)
    mad = statistics.median([abs(x - med) for x in v])
    if mad == 0:
        return None
    return med, mad


def nivel_desde_z(z: float | None, sentido: str | None) -> str:
    if z is None:
        return "sin_referencia"
    if sentido == "alto":
        zz = z
    elif sentido == "bajo":
        zz = -z
    else:
        zz = abs(z)
    if zz >= Z_ALERTA:
        return "alerta"
    if zz >= Z_ATENCION:
        return "atencion"
    return "normal"


def calcular_anomalias(registros: list[dict]) -> list[dict]:
    """z robusto por variable con sentido_alerta, sobre observaciones con calidad = valido."""
    salida = []
    for vid, meta in VAR.items():
        if not meta.get("sentido_alerta"):
            continue
        obs = [r for r in registros if r["variable"] == vid and r["calidad"] == "valido" and r["valor"] is not None]
        ref = z_robusto([r["valor"] for r in obs])
        if ref is None:
            continue
        med, mad = ref
        for r in obs:
            z = 0.6745 * (r["valor"] - med) / mad
            nivel = nivel_desde_z(z, meta["sentido_alerta"])
            salida.append(dict(fecha=r["fecha"], periodo=r["periodo"], variable=vid, valor=_r(r["valor"]),
                               unidad=meta["unidad"], z_robusto=_r(z, 2), mediana_referencia=_r(med),
                               mad_referencia=_r(mad), n_referencia=len(obs), nivel=nivel))
    return salida


def _texto_alerta(a: dict, nombre_emb: str) -> str:
    meta = VAR[a["variable"]]
    dirc = "por encima" if a["z_robusto"] > 0 else "por debajo"
    cuando = f"en {a['fecha'][:7]}" if a["periodo"] == "mensual" else f"el {a['fecha']}"
    return (f"{meta['nombre']} en {nombre_emb} {cuando}: {a['valor']:.3f} {meta['unidad']}, "
            f"{dirc} de lo habitual (z = {a['z_robusto']}).")


VARS_BITACORA = [("ndti_mediana", "NDTI", 3, ""), ("area_agua", "lámina de agua", 2, " km²")]


def _rango(valores):
    ref = z_robusto(valores)
    if ref is None:
        return None
    med, mad = ref
    h = Z_ATENCION * mad / 0.6745
    return med - h, med + h, med


def _fmt(x, nd):
    return f"{x:.{nd}f}".replace(".", ",").replace("-", "−")


def _mes_txt(fecha):
    m = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
    return f"{m[int(fecha[5:7]) - 1]} {fecha[:4]}"


def _mes_siguiente(fecha):
    y, m = int(fecha[:4]), int(fecha[5:7])
    y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return f"{y:04d}-{m:02d}-01"


def generar_bitacora(regs_mensuales: list[dict], nombre_emb: str) -> dict:
    """Pronóstico de referencia (línea base estadística) y su verificación, mes a mes.

    Para cada mes válido se calcula el rango esperado con los meses válidos ANTERIORES
    (mediana ± Z_ATENCION · MAD / 0,6745) y se verifica si el valor observado cayó dentro.
    """
    serie = {}
    ids = {v for v, _, _, _ in VARS_BITACORA}
    for r in regs_mensuales:
        if r["variable"] in ids and r["calidad"] == "valido" and r["valor"] is not None:
            serie.setdefault(r["fecha"], {})[r["variable"]] = r["valor"]
    fechas = sorted(serie)
    entradas, aciertos, total = [], 0, 0
    for i, f in enumerate(fechas):
        obs = serie[f]
        esperado, verif = {}, {}
        for var, etiqueta, nd, _u in VARS_BITACORA:
            prev = [serie[g][var] for g in fechas[:i] if var in serie[g]]
            rg = _rango(prev)
            if rg is None or var not in obs:
                continue
            lo, hi, med = rg
            dentro = lo <= obs[var] <= hi
            esperado[var] = [_r(lo, 4), _r(hi, 4)]
            verif[var] = dentro
            aciertos += int(dentro); total += 1
        partes = []
        for var, etiqueta, nd, u in VARS_BITACORA:
            if var not in obs:
                continue
            txt = f"{etiqueta} {_fmt(obs[var], nd)}{u}"
            if var in esperado:
                lo, hi = esperado[var]
                txt += (" dentro de lo esperado" if verif[var] else " FUERA de lo esperado") + f" ({_fmt(lo, nd)} a {_fmt(hi, nd)}{u})"
            partes.append(txt)
        if i > 0:
            ant = serie[fechas[i - 1]]
            if "area_agua" in obs and "area_agua" in ant:
                dif = obs["area_agua"] - ant["area_agua"]
                partes.append(f"lámina {'+' if dif >= 0 else '−'}{_fmt(abs(dif), 2)} km² frente a {_mes_txt(fechas[i - 1])}")
        entradas.append(dict(fecha=f, periodo="mensual", observado={k: _r(v, 4) for k, v in obs.items()},
                             esperado=esperado, verificacion=verif,
                             aciertos=sum(verif.values()), evaluados=len(verif),
                             texto=f"{nombre_emb}, {_mes_txt(f)}: " + "; ".join(partes) + "."))
    pron = None
    if fechas:
        sig = _mes_siguiente(fechas[-1])
        rangos = {}
        for var, _, _, _ in VARS_BITACORA:
            rg = _rango([serie[g][var] for g in fechas if var in serie[g]])
            if rg:
                rangos[var] = [_r(rg[0], 4), _r(rg[1], 4)]
        pron = dict(periodo=sig[:7], fecha=sig, rangos=rangos, n_referencia=len(fechas))
    return dict(metodo=dict(nombre="pronóstico de referencia (línea base estadística)",
                            formula="rango = mediana ± 2 · MAD / 0,6745 de los meses válidos anteriores",
                            referencia="Iglewicz y Hoaglin (1993); verificación: Wilks (2011)",
                            nota="No es un modelo físico: es la línea base contra la que se compara cualquier modelo."),
                desempeno=dict(aciertos=aciertos, evaluaciones=total,
                               tasa=_r(aciertos / total, 3) if total else None),
                pronostico=pron, entradas=list(reversed(entradas)))


def construir(paquete: dict, salida: Path, generado_utc: str, origen: str = "resultados_O2_v1_1"):
    base = salida / "api" / "v1"
    gen_dt = datetime.fromisoformat(generado_utc.replace("Z", "+00:00"))
    tam = {}
    catalogo_emb = []
    estado_emb = {}

    for emb_id, e in paquete["embalses"].items():
        d = base / emb_id
        series = paquete["embalses"][emb_id]["series"]
        regs = []
        for s in series:
            r = {k: s.get(k) for k in CAMPOS_SERIE}
            r["valor"] = _r(r["valor"])
            r["cobertura_pct"] = _r(r["cobertura_pct"], 2)
            regs.append(r)
        periodos = sorted({r["periodo"] for r in regs})
        archivos_serie = {}
        for p in periodos:
            rp = [r for r in regs if r["periodo"] == p]
            rp.sort(key=lambda r: (r["fecha"], r["variable"]))
            nombre = f"serie_{p}"
            tam[f"{emb_id}/{nombre}.json"] = _escribir_json(d / f"{nombre}.json", dict(
                esquema=ESQUEMA, embalse=emb_id, periodo=p, generado_utc=generado_utc,
                n_registros=len(rp), campos=CAMPOS_SERIE, registros=rp))
            _escribir_csv(d / f"{nombre}.csv", rp, CAMPOS_SERIE)
            archivos_serie[p] = dict(json=f"{emb_id}/{nombre}.json", csv=f"{emb_id}/{nombre}.csv")

        # --- base de alertas: escena si existe; si no, mensual
        p_alerta = "escena" if "escena" in periodos else "mensual"
        regs_alerta = [r for r in regs if r["periodo"] == p_alerta]
        anom = calcular_anomalias(regs_alerta)
        anom.sort(key=lambda a: (a["fecha"], a["variable"]))
        historico = [dict(a, mensaje=_texto_alerta(a, e["nombre"])) for a in anom if a["nivel"] in ("atencion", "alerta")]

        # --- última observación y última válida
        fechas = sorted({r["fecha"] for r in regs_alerta})
        def _cal(f):
            c = [r for r in regs_alerta if r["fecha"] == f and r["variable"] == "cobertura_valida"]
            return (c[0]["calidad"], c[0]["valor"]) if c else (None, None)
        ultima = fechas[-1] if fechas else None
        validas = [f for f in fechas if _cal(f)[0] == "valido"]
        ultima_valida = validas[-1] if validas else None

        def _edad(f):
            if not f:
                return None
            return (gen_dt.date() - date.fromisoformat(f)).days

        indicadores = []
        for vid in ["ndti_mediana", "razon_b04_b03_mediana", "b04_mediana", "area_agua", "area_agua_s1",
                    "cobertura_valida", "ndci_mediana", "sst_estimado_mediana", "turbidez_estimada_mediana",
                    "ndssi_mediana", "area_agua_rf", "lluvia_cuenca_7d", "lluvia_cuenca_mensual"]:
            meta = VAR[vid]
            cand = [r for r in regs_alerta if r["variable"] == vid and r["fecha"] == ultima_valida]
            if not cand:
                continue
            r = cand[0]
            a = [x for x in anom if x["variable"] == vid and x["fecha"] == r["fecha"]]
            indicadores.append(dict(variable=vid, nombre=meta["nombre"], valor=r["valor"], unidad=meta["unidad"],
                                    tipo_dato=r["tipo_dato"], fecha=r["fecha"], calidad=r["calidad"],
                                    z_robusto=(a[0]["z_robusto"] if a else None),
                                    nivel=(a[0]["nivel"] if a else ("sin_referencia" if meta.get("sentido_alerta") else "no_aplica"))))
        activas = [h for h in historico if h["fecha"] == ultima_valida]
        niveles = [i["nivel"] for i in indicadores if i["nivel"] != "no_aplica"]
        estado_general = ("sin_datos" if not indicadores else
                          "alerta" if "alerta" in niveles else
                          "atencion" if "atencion" in niveles else "normal")
        cal_u, cob_u = _cal(ultima) if ultima else (None, None)

        # --- capas de mapa (PNG + límites para Leaflet ImageOverlay)
        capas_idx = []
        for c in e.get("capas", []):
            rel = f"{emb_id}/capas/{c['mes']}_{c['tipo']}.png"
            (base / rel).parent.mkdir(parents=True, exist_ok=True)
            if c.get("png"):
                (base / rel).write_bytes(base64.b64decode(c["png"].split(",", 1)[1]))
            elif c.get("archivo") and Path(c["archivo"]).exists():
                (base / rel).write_bytes(Path(c["archivo"]).read_bytes())
            else:
                continue
            capas_idx.append(dict(fecha=f"{c['mes']}-01", periodo="mensual", capa=c["tipo"], url=rel,
                                  limites=e["bounds"]))
        leyendas = paquete.get("leyendas", {})
        tam[f"{emb_id}/capas.json"] = _escribir_json(d / "capas.json", dict(
            esquema=ESQUEMA, embalse=emb_id, generado_utc=generado_utc, crs_limites="EPSG:4326 [[sur, oeste], [norte, este]]",
            leyendas=dict(
                rgb=dict(tipo="color_natural", bandas=["B04", "B03", "B02"]),
                ndwi=dict(leyendas.get("ndwi", {}), etiqueta="NDWI"),
                **{k: v for k, v in leyendas.items() if k not in ("ndwi",)}),
            capas=capas_idx))

        # --- geometrías
        tam[f"{emb_id}/dominio.geojson"] = _escribir_json(d / "dominio.geojson", dict(
            type="FeatureCollection", features=[e["dominio"]]))
        # un archivo por periodo (liviano para el celular) + índice
        pol_idx = []
        grupos = {}
        for ft in e["poligonos"]["features"]:
            pr = ft.get("properties", {})
            clave = (pr.get("fecha") or "")[:7] or "sin_fecha"
            grupos.setdefault(clave, []).append(dict(type="Feature", properties=pr,
                                                     geometry=_redondear_geom(ft["geometry"])))
        for clave, fts in sorted(grupos.items()):
            rel = f"{emb_id}/poligonos/{clave}.geojson"
            tam[rel] = _escribir_json(base / rel, dict(type="FeatureCollection", features=fts))
            pr = fts[0]["properties"]
            pol_idx.append(dict(periodo_id=clave, fecha=pr.get("fecha"), periodo=pr.get("periodo"),
                                area_km2=_r(pr.get("valor"), 4), calidad=pr.get("calidad"), url=rel))
        tam[f"{emb_id}/poligonos.json"] = _escribir_json(d / "poligonos.json", dict(
            esquema=ESQUEMA, embalse=emb_id, generado_utc=generado_utc,
            nota="Polígonos de agua NDWI > 0 por compuesto mensual; coordenadas redondeadas a 5 decimales (~1 m).",
            poligonos=pol_idx))

        # --- alertas
        tam[f"{emb_id}/alertas.json"] = _escribir_json(d / "alertas.json", dict(
            esquema=ESQUEMA, embalse=emb_id, generado_utc=generado_utc,
            metodo=dict(nombre="z robusto modificado", formula="Mi = 0.6745 · (x − mediana) / MAD",
                        referencia="Iglewicz y Hoaglin (1993)", umbral_atencion=Z_ATENCION, umbral_alerta=Z_ALERTA,
                        base=f"observaciones '{p_alerta}' con calidad = valido", n_minimo=N_MIN_REFERENCIA,
                        nota="Las alertas indican valores inusuales para este embalse, no concentraciones calibradas."),
            activas=activas, historico=historico))

        # --- bitácora analítica y pronóstico de referencia (mensual)
        bit = generar_bitacora([r for r in regs if r["periodo"] == "mensual"], e["nombre"])
        tam[f"{emb_id}/bitacora.json"] = _escribir_json(d / "bitacora.json", dict(
            esquema=ESQUEMA, embalse=emb_id, generado_utc=generado_utc, **bit))

        # --- extras del cuaderno O3 (si existen)
        extras = {}
        if e.get("cuenca"):
            tam[f"{emb_id}/cuenca.geojson"] = _escribir_json(d / "cuenca.geojson", dict(
                type="FeatureCollection", features=[e["cuenca"]]))
            extras["cuenca"] = f"{emb_id}/cuenca.geojson"
        if e.get("bosque"):
            tam[f"{emb_id}/cuenca_bosque.json"] = _escribir_json(d / "cuenca_bosque.json", dict(
                esquema=ESQUEMA, embalse=emb_id, generado_utc=generado_utc, **e["bosque"]))
            extras["bosque"] = f"{emb_id}/cuenca_bosque.json"
        if e.get("clasificador"):
            tam[f"{emb_id}/clasificador.json"] = _escribir_json(d / "clasificador.json", dict(
                esquema=ESQUEMA, embalse=emb_id, generado_utc=generado_utc, **e["clasificador"]))
            extras["clasificador"] = f"{emb_id}/clasificador.json"

        # --- resumen (pantalla principal del celular)
        resumen = dict(
            esquema=ESQUEMA, generado_utc=generado_utc,
            embalse=dict(id=emb_id, nombre=e["nombre"], region=e["region"], presa=e["presa"],
                         area_referencia_km2=e["area_referencia_km2"]),
            estado_general=estado_general,
            ultima_escena=dict(fecha=ultima, periodo=p_alerta, calidad=cal_u, cobertura_pct=_r(cob_u, 1),
                               edad_dias=_edad(ultima)),
            ultima_escena_valida=dict(fecha=ultima_valida, edad_dias=_edad(ultima_valida)),
            indicadores=indicadores,
            alertas_activas=activas,
            calidad_global=e.get("qc", {}),
            enlaces=dict(series=archivos_serie, alertas=f"{emb_id}/alertas.json", capas=f"{emb_id}/capas.json",
                         poligonos=f"{emb_id}/poligonos.json", dominio=f"{emb_id}/dominio.geojson",
                         bitacora=f"{emb_id}/bitacora.json", **extras),
            pronostico=bit.get("pronostico"),
            sintesis=(bit["entradas"][0]["texto"] if bit.get("entradas") else None))
        tam[f"{emb_id}/resumen.json"] = _escribir_json(d / "resumen.json", resumen)

        catalogo_emb.append(dict(id=emb_id, nombre=e["nombre"], region=e["region"], presa=e["presa"],
                                 limites=e["bounds"], area_referencia_km2=e["area_referencia_km2"],
                                 resumen=f"{emb_id}/resumen.json"))
        estado_emb[emb_id] = dict(ultima_escena=ultima, ultima_escena_valida=ultima_valida,
                                  estado_general=estado_general)

    tam["catalogo.json"] = _escribir_json(base / "catalogo.json", dict(
        esquema=ESQUEMA, version_api=VERSION_API, generado_utc=generado_utc,
        embalses=catalogo_emb,
        variables=VARIABLES,
        valores_calidad=dict(valido="≥ 90 % del dominio despejado", parcial="60–90 %", no_valido="< 60 %"),
        valores_tipo_dato=dict(observado="medido o derivado directamente del satélite",
                               estimado_no_calibrado="convertido a unidades físicas con coeficientes de literatura, sin muestras de campo",
                               modelo="salida de un modelo entrenado", auxiliar="dato de contexto de otra fuente (lluvia, bosque)",
                               simulado="salida de simulación del equipo investigador", demostracion="dato ficticio solo para pruebas"),
        niveles=dict(normal=f"|z| < {Z_ATENCION}", atencion=f"{Z_ATENCION} ≤ z < {Z_ALERTA}", alerta=f"z ≥ {Z_ALERTA}",
                     sin_referencia=f"menos de {N_MIN_REFERENCIA} observaciones válidas",
                     no_aplica="variable descriptiva, no se evalúa como alerta")))

    tam["estado.json"] = _escribir_json(base / "estado.json", dict(
        esquema=ESQUEMA, version_api=VERSION_API, generado_utc=generado_utc,
        version_procesamiento=paquete.get("version"), origen=origen, exito=True,
        frecuencia="diaria (cuando el proceso automático esté activo)", embalses=estado_emb))
    return tam


if __name__ == "__main__":
    src, out = Path(sys.argv[1]), Path(sys.argv[2])
    gen = sys.argv[sys.argv.index("--generado") + 1] if "--generado" in sys.argv else \
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    paq = json.loads(src.read_text(encoding="utf-8"))
    t = construir(paq, out, gen)
    for k, v in sorted(t.items()):
        print(f"{v/1024:8.1f} KB  {k}")
