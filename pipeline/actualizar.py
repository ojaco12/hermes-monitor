"""HERMES 64400 · Actualización diaria (GitHub Actions).

Uso:  python pipeline/actualizar.py [--completo]

- Primera vez (sin estado en datos/): procesa todo el periodo desde 2024-01.
- Después: solo procesa las imágenes nuevas y recalcula el mes en curso y el anterior.
- Escribe el estado en datos/ y la API pública en docs/api/v1/ (GitHub Pages).
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
import hermes_gee as H          # noqa: E402
import construir_api as API     # noqa: E402

DATOS = RAIZ / "datos"
DOCS = RAIZ / "docs"


def _leer_csv(ruta):
    return pd.read_csv(ruta, dtype={"mes": str, "fecha": str}) if ruta.exists() else pd.DataFrame()


def _leer_json(ruta, defecto):
    return json.loads(ruta.read_text(encoding="utf-8")) if ruta.exists() else defecto


def _escribir_json(ruta, obj):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    ruta.write_text(json.dumps(obj, ensure_ascii=False, default=str), encoding="utf-8")


def main(completo=False):
    inicio = datetime.now(timezone.utc)
    DATOS.mkdir(exist_ok=True)
    H.inicializar()
    H.preparar_contexto(DATOS)
    estado_prev = _leer_json(DATOS / "estado_pipeline.json", {})
    leyendas = _leer_json(DATOS / "leyendas.json", None)
    paquete = {"esquema": "hermes-o3-paquete/1.0", "version": H.VERSION, "tipo_dato": H.TIPO_DATO,
               "generado_utc": inicio.isoformat(timespec="seconds"), "embalses": {}}
    resumen_ejec = {}

    for clave, cfg in H.EMBALSES.items():
        print(f"\n=== {cfg['nombre']} ===", flush=True)
        inv = H.inventario(clave)
        inv_prev = _leer_csv(DATOS / f"inventario_{clave}.csv")
        mens_prev = _leer_csv(DATOS / f"metricas_mensual_{clave}.csv")
        primera = completo or mens_prev.empty
        nuevas = sorted(set(inv.fecha) - set(inv_prev.get("fecha", pd.Series(dtype=str))))
        meses_todos = sorted(inv.fecha.str[:7].unique())
        if primera:
            meses_calc = meses_todos
        else:
            ult2 = meses_todos[-2:]
            meses_calc = sorted({f[:7] for f in nuevas} | set(ult2))
        print(f"imágenes nuevas: {len(nuevas)} · meses a calcular: {len(meses_calc)}", flush=True)

        # --- métricas mensuales
        m_new = H.metricas_mensuales(clave, meses_calc) if meses_calc else pd.DataFrame()
        cols_rf = ["area_agua_rf_km2", "iou_rf_ndwi"]
        if not mens_prev.empty:
            mens_prev = mens_prev[~mens_prev.mes.isin(meses_calc)]
        mensual = pd.concat([mens_prev.drop(columns=[c for c in cols_rf if c in mens_prev], errors="ignore"), m_new],
                            ignore_index=True).sort_values("mes").reset_index(drop=True)

        # --- clasificador: se reentrena en cada ejecución (si falla, el resto del proceso sigue)
        rf_prev = mens_prev[["mes"] + [c for c in cols_rf if c in mens_prev]] if not mens_prev.empty and "area_agua_rf_km2" in mens_prev else pd.DataFrame(columns=["mes"] + cols_rf)
        rf_viejo = _leer_json(DATOS / f"clasificador_{clave}.json", {}).get("metodo_version") != H.RF_VERSION
        if rf_viejo:
            rf_prev = pd.DataFrame(columns=["mes"] + cols_rf)
        try:
            clf, rf_info = H.entrenar_rf(clave, mensual)
            meses_rf = [m for m in mensual[mensual.calidad.isin(["valido", "parcial"])].mes
                        if primera or rf_viejo or m in meses_calc or m not in set(rf_prev.mes)]
            rf_new = H.aplicar_rf(clave, clf, meses_rf)
            rf_all = pd.concat([rf_prev[~rf_prev.mes.isin(rf_new.mes)], rf_new], ignore_index=True)
            mensual = mensual.merge(rf_all, on="mes", how="left")
            rf_info = H.criterio_rf(rf_info, mensual)
            print(f"  clasificador: exactitud (meses no vistos) {rf_info['exactitud_global']} · kappa {rf_info['kappa']} · "
                  f"IoU con NDWI {rf_info['iou_rf_ndwi_mediana']} → {rf_info['estado']}", flush=True)
        except Exception as exc:
            print("  CLASIFICADOR FALLÓ:", str(exc)[:400], flush=True)
            clf = None
            rf_info = {"metodo_version": "error", "estado": "error", "error": str(exc)[:400], "exactitud_global": None}
            mensual = mensual.merge(rf_prev, on="mes", how="left") if not rf_prev.empty else mensual.assign(
                area_agua_rf_km2=float("nan"), iou_rf_ndwi=float("nan"))

        # --- serie por imagen (solo fechas nuevas)
        diario = _leer_csv(DATOS / f"metricas_diario_{clave}.csv")
        if cfg["series_por_escena"]:
            fechas = inv.fecha.tolist() if (primera or diario.empty) else nuevas
            d_new = H.metricas_diarias(clave, fechas) if fechas else pd.DataFrame()
            if not d_new.empty:
                diario = pd.concat([diario[~diario.fecha.isin(d_new.fecha)] if not diario.empty else diario, d_new],
                                   ignore_index=True).sort_values("fecha").reset_index(drop=True)

        # --- bosque (anual, una vez) y alertas RADD (últimos 3 meses)
        bosque = _leer_json(DATOS / f"bosque_{clave}.json", {})
        try:
            if not bosque.get("perdida_anual"):
                bosque.update(H.perdida_bosque(clave))
        except Exception as exc:
            print("  Hansen no disponible:", str(exc)[:120])
        try:
            meses_radd = meses_todos if not bosque.get("alertas_mensuales") else meses_todos[-3:]
            nuevas_alertas = {a["mes"]: a for a in H.alertas_radd(clave, meses_radd)}
            previas = {a["mes"]: a for a in bosque.get("alertas_mensuales", [])}
            previas.update(nuevas_alertas)
            bosque["alertas_mensuales"] = [previas[k] for k in sorted(previas)]
        except Exception as exc:
            print("  RADD no disponible:", str(exc)[:400], flush=True)
        bosque.update({"fuente_perdida": H.FUENTE_HANSEN, "fuente_alertas": H.FUENTE_RADD,
                       "bosque_definicion": f"dosel >= {H.BOSQUE_COBERTURA_MIN} % en 2000"})
        H.BOSQUE[clave] = bosque

        # --- polígonos de los meses recalculados
        pol = _leer_json(DATOS / f"poligonos_agua_{clave}.geojson", {"type": "FeatureCollection", "features": []})
        recalc = set(meses_calc)
        feats = [f for f in pol["features"] if f["properties"]["fecha"][:7] not in recalc]
        for _, fila in mensual[mensual.mes.isin(recalc) & mensual.calidad.isin(["valido", "parcial"])].iterrows():
            try:
                f = H.poligono_mes(clave, fila)
                if f:
                    feats.append(f)
            except Exception as exc:
                print("  polígono omitido", fila.mes, str(exc)[:100])
        pol = {"type": "FeatureCollection", "name": f"espejo_agua_{clave}",
               "features": sorted(feats, key=lambda f: f["properties"]["fecha"])}

        # --- leyendas fijas (se calculan la primera vez con Amaní)
        if leyendas is None:
            leyendas = H.calcular_leyendas(mensual)
            _escribir_json(DATOS / "leyendas.json", leyendas)

        # --- guardar estado (antes de las capas: si algo falla después, lo calculado no se pierde)
        inv.to_csv(DATOS / f"inventario_{clave}.csv", index=False)
        mensual.to_csv(DATOS / f"metricas_mensual_{clave}.csv", index=False)
        if not diario.empty:
            diario.to_csv(DATOS / f"metricas_diario_{clave}.csv", index=False)
        _escribir_json(DATOS / f"bosque_{clave}.json", bosque)
        _escribir_json(DATOS / f"clasificador_{clave}.json", rf_info)
        _escribir_json(DATOS / f"poligonos_agua_{clave}.geojson", pol)

        # --- capas PNG: meses recientes válidos/parciales; se regeneran solo los recalculados
        carpeta = DOCS / "api" / "v1" / clave / "capas"
        objetivo = mensual[mensual.calidad.isin(["valido", "parcial"])].mes.tolist()[-H.N_CAPAS_MAX:]
        capas = []
        for mes in objetivo:
            existentes = sorted(carpeta.glob(f"{mes}_*.png"))
            if mes in recalc or not existentes:
                try:
                    capas += H.capas_mes(clave, mes, leyendas, clf, carpeta)
                except Exception as exc:
                    print("  capas omitidas", mes, str(exc)[:200], flush=True)
            else:
                capas += [{"mes": mes, "tipo": p.stem.split("_", 1)[1], "archivo": str(p)} for p in existentes]
        for p in carpeta.glob("*.png"):
            if p.stem.split("_", 1)[0] not in objetivo:
                p.unlink()

        # --- series largas y paquete
        partes = [H.a_formato_largo(mensual, clave, "mensual")]
        if not diario.empty:
            partes.append(H.a_formato_largo(diario, clave, "escena"))
        serie = pd.concat(partes, ignore_index=True)
        v = mensual.query("calidad == 'valido'")
        qc = {"embalse": clave, "meses_con_escenas": len(mensual), "meses_validos": int((mensual.calidad == "valido").sum()),
              "meses_parciales": int((mensual.calidad == "parcial").sum()),
              "meses_no_validos": int((mensual.calidad == "no_valido").sum()),
              "cobertura_valida_mediana_pct": round(float(mensual.cobertura_valida_pct.median()), 1),
              "area_agua_s2_mediana_validos_km2": round(float(v.area_agua_km2.median()), 2),
              "cuenca_km2": H.CUENCAS[clave]["area_km2"], "escala_m": H.ESCALA_M}
        paquete["embalses"][clave] = {
            "nombre": cfg["nombre"], "region": cfg["region"], "presa": cfg["presa"],
            "area_referencia_km2": cfg["area_referencia_km2"], "bounds": H.limites(clave),
            "dominio": H.DOMINIOS[clave], "poligonos": pol,
            "series": json.loads(serie.to_json(orient="records")), "capas": capas, "qc": qc,
            "cuenca": H.CUENCAS[clave]["feature"], "bosque": bosque, "clasificador": rf_info}
        resumen_ejec[clave] = {"imagenes_nuevas": len(nuevas), "meses_calculados": len(meses_calc),
                               "ultima_imagen": inv.fecha.max(), "rf_exactitud": rf_info["exactitud_global"]}

    paquete["leyendas"] = leyendas
    gen = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tam = API.construir(paquete, DOCS, gen, origen="proceso_automatico_github_actions")
    estado = {"ultima_ejecucion_utc": gen, "duracion_min": round((datetime.now(timezone.utc) - inicio).total_seconds() / 60, 1),
              "version": H.VERSION, "escala_m": H.ESCALA_M, "embalses": resumen_ejec,
              "ejecuciones": estado_prev.get("ejecuciones", 0) + 1}
    _escribir_json(DATOS / "estado_pipeline.json", estado)
    print("\nAPI:", len(tam), "archivos ·", json.dumps(estado, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main(completo="--completo" in sys.argv)
