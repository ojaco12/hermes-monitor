# HERMES · Monitoreo satelital de embalses (O3)

Proyecto **HERMES 64400** · Universidad Nacional de Colombia, Sede Manizales.
Autor: Óscar Andrés Tepud Jácome · Tutora: Ingrid Milena Cholo Camargo.

Sistema de monitoreo en **tiempo casi real** de sedimentos, agua, algas y cuenca para los embalses
**Amaní (Central Miel I)** y **Betania**, con imágenes Sentinel-2 y Sentinel-1 procesadas en Google Earth Engine.

## Cómo funciona

```
Earth Engine ──► GitHub Actions (1 vez al día) ──► docs/api/v1 (GitHub Pages) ──► dashboard web y app móvil
```

| Carpeta | Contenido |
|---|---|
| `pipeline/` | Procesamiento (`hermes_gee.py`), orquestador diario (`actualizar.py`) y constructor de la API (`construir_api.py`) |
| `datos/` | Estado del proceso: métricas, inventarios, polígonos, cuenca, bosque, clasificador (se actualiza solo) |
| `docs/` | Sitio publicado: dashboard (`index.html`) y API pública (`api/v1/`) |
| `explorador/` | Explorador en vivo para Earth Engine Apps |
| `.github/workflows/` | Programación diaria (10:17 UTC = 05:17 Colombia) |

## Credenciales (sin llaves)

GitHub Actions se autentica en Google Cloud con **federación de identidad de cargas de trabajo**
(Workload Identity Federation): GitHub emite un token temporal que Google acepta solo para el
repositorio `ojaco12/hermes-monitor`, y con él actúa la cuenta de servicio
`hermes-bot@o3-proyecto-de-sedimentos.iam.gserviceaccount.com`. **No existe ninguna llave guardada.**

La cuenta de servicio tiene solo los roles **Earth Engine Resource Viewer** y **Service Usage Consumer**.

## Ejecutar a mano

*Actions → Actualización diaria HERMES → Run workflow*. Marque **completo** solo la primera vez
o si cambia el método. En local: `pip install -r pipeline/requirements.txt` y `python pipeline/actualizar.py`
(con `earthengine authenticate` y `GEE_PROJECT` definido).

## Limitaciones

NDTI, rojo/verde, NDSSI y NDCI son indicadores **relativos**; SST (mg/L) y turbidez (FNU) son
**estimaciones sin calibración de campo**. Detalle completo en el informe O3 y en `catalogo.json`.
