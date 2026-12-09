// HERMES 64400 · Explorador en vivo (Earth Engine App)
// Calcula en el momento, en los servidores de Google, el compuesto del periodo elegido.
// Mismo método que el proceso O3: Sentinel-2 L2A, Cloud Score+ >= 0,60 + SCL, NDWI > 0 para agua.
// Índices relativos sin calibrar; SST con coeficientes de Nechad et al. (2010), sin calibración local.

var EMBALSES = {
  'Amaní (Central Miel I)': {centro: [-74.93, 5.53], zoom: 12, aoi: [-75.06, 5.42, -74.86, 5.63]},
  'Betania (Huila)': {centro: [-75.45, 2.68], zoom: 11, aoi: [-75.62, 2.50, -75.30, 2.85]}
};
var DASHBOARD_URL = 'https://ojaco12.github.io/hermes-monitor/';   // <-- se cambia en el Paso 3
var CS = ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED');
var NECHAD = {A: 355.85, B: 1.74, C: 0.1728};

function indices(r) {
  var rojo = r.select('rojo');
  var sst = rojo.multiply(NECHAD.A).divide(ee.Image(1).subtract(rojo.divide(NECHAD.C))).add(NECHAD.B).rename('sst');
  return r.addBands([
    r.normalizedDifference(['verde', 'nir']).rename('ndwi'),
    r.normalizedDifference(['rojo', 'verde']).rename('ndti'),
    r.normalizedDifference(['re1', 'rojo']).rename('ndci'),
    sst
  ]);
}

function coleccion(aoi, ini, fin) {
  return ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
    .filterBounds(aoi).filterDate(ini, fin)
    .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 80))
    .linkCollection(CS, ['cs_cdf'])
    .map(function (img) {
      var cs = ee.Image(ee.Algorithms.If(img.bandNames().contains('cs_cdf'), img.select('cs_cdf'), ee.Image(1)));
      var ok = img.select('SCL').remap([0, 1, 3, 8, 9, 10, 11], [0, 0, 0, 0, 0, 0, 0], 1).and(cs.gte(0.6));
      var r = img.select(['B2', 'B3', 'B4', 'B5', 'B8']).divide(10000).max(0)
        .rename(['azul', 'verde', 'rojo', 're1', 'nir']);
      return indices(r).updateMask(ok).copyProperties(img, ['system:time_start']);
    });
}

function compuesto(aoi, ini, fin) {
  var col = coleccion(aoi, ini, fin);
  var vacio = ee.Image.constant([0, 0, 0, 0, 0, 0, 0, 0, 0])
    .rename(['azul', 'verde', 'rojo', 're1', 'nir', 'ndwi', 'ndti', 'ndci', 'sst']).updateMask(0);
  return {img: ee.Image(ee.Algorithms.If(col.size().gt(0), col.median(), vacio)), n: col.size()};
}

var CAPAS = {
  'Color natural': {fn: function (c) { return c; }, vis: {bands: ['rojo', 'verde', 'azul'], min: 0, max: 0.12, gamma: 1.3}},
  'Agua (NDWI)': {fn: function (c) { return c.select('ndwi'); }, vis: {min: -1, max: 1, palette: ['8c510a', 'f6e8c3', 'c7eae5', '01665e']},
    leyenda: ['tierra', 'agua']},
  'Turbidez (NDTI, relativo)': {fn: function (c) { return c.select('ndti').updateMask(c.select('ndwi').gt(0)); },
    vis: {min: -0.55, max: -0.1, palette: ['ffffd4', 'fed98e', 'fe9929', 'd95f0e', '993404']}, leyenda: ['más clara', 'más turbia']},
  'Clorofila (NDCI, relativo)': {fn: function (c) { return c.select('ndci').updateMask(c.select('ndwi').gt(0)); },
    vis: {min: -0.3, max: 0.2, palette: ['f7fcf5', 'c7e9c0', '74c476', '238b45', '00441b']}, leyenda: ['menos', 'más']},
  'SST estimado (mg/L, sin calibrar)': {fn: function (c) { return c.select('sst').updateMask(c.select('ndwi').gt(0)); },
    vis: {min: 1, max: 15, palette: ['fff7ec', 'fdd49e', 'fc8d59', 'd7301f', '7f0000']}, leyenda: ['1 mg/L', '15 mg/L']}
};

// ---------------------------------------------------------------- interfaz
var mapa = ui.Map();
mapa.setOptions('SATELLITE');
mapa.style().set('cursor', 'crosshair');
var panel = ui.Panel({style: {width: '360px', padding: '12px'}});
var estilo = {titulo: {fontSize: '20px', fontWeight: 'bold', color: '0f2a44'},
              sub: {fontSize: '12px', color: '5b6675'}, eti: {fontSize: '12px', fontWeight: 'bold', color: '3a4554', margin: '10px 0 2px 8px'}};
panel.add(ui.Label('HERMES · Explorador en vivo', estilo.titulo));
panel.add(ui.Label('Cálculo en el momento sobre Sentinel-2 (Earth Engine). Haz clic en el agua para ver la serie de turbidez de ese punto.', estilo.sub));

var hoy = new Date();
var anios = [];
for (var a = 2024; a <= hoy.getFullYear(); a++) { anios.push(String(a)); }
var MESES = ['Enero', 'Febrero', 'Marzo', 'Abril', 'Mayo', 'Junio', 'Julio', 'Agosto', 'Septiembre', 'Octubre', 'Noviembre', 'Diciembre'];

var selEmb = ui.Select({items: Object.keys(EMBALSES), value: 'Amaní (Central Miel I)'});
var chkReciente = ui.Checkbox('Últimos 30 días (lo más reciente)', true);
var selAnio = ui.Select({items: anios, value: String(hoy.getFullYear())});
var selMes = ui.Select({items: MESES, value: MESES[hoy.getMonth()]});
var selCapa = ui.Select({items: Object.keys(CAPAS), value: 'Turbidez (NDTI, relativo)'});
var info = ui.Label('', estilo.sub);
var leyenda = ui.Panel();
var grafica = ui.Panel();

panel.add(ui.Label('Embalse', estilo.eti)); panel.add(selEmb);
panel.add(ui.Label('Periodo', estilo.eti)); panel.add(chkReciente);
panel.add(ui.Panel([selAnio, selMes], ui.Panel.Layout.flow('horizontal')));
panel.add(ui.Label('Capa', estilo.eti)); panel.add(selCapa);
panel.add(leyenda); panel.add(info); panel.add(grafica);
panel.add(ui.Label('Ver el dashboard oficial →', {fontSize: '12px', color: '1f5a8a'}, DASHBOARD_URL));
panel.add(ui.Label('Índices relativos sin calibración de campo. Proyecto HERMES 64400 · UNAL Manizales.', estilo.sub));

function periodo() {
  if (chkReciente.getValue()) {
    var fin = ee.Date(Date.now());
    return {ini: fin.advance(-30, 'day'), fin: fin, txt: 'últimos 30 días'};
  }
  var m = MESES.indexOf(selMes.getValue()) + 1;
  var ini = ee.Date.fromYMD(Number(selAnio.getValue()), m, 1);
  return {ini: ini, fin: ini.advance(1, 'month'), txt: selMes.getValue() + ' ' + selAnio.getValue()};
}

function dibujarLeyenda(def) {
  leyenda.clear();
  if (!def.leyenda) { return; }
  var paleta = def.vis.palette;
  var barra = ui.Thumbnail({image: ee.Image.pixelLonLat().select(0), params: {
    bbox: [0, 0, 1, 0.1], dimensions: '300x12', format: 'png', min: 0, max: 1, palette: paleta}, style: {margin: '4px 8px'}});
  leyenda.add(barra);
  leyenda.add(ui.Panel([ui.Label(def.leyenda[0], estilo.sub), ui.Label(def.leyenda[1], {fontSize: '12px', color: '5b6675', margin: '4px 8px 0 170px'})],
    ui.Panel.Layout.flow('horizontal')));
}

function actualizar() {
  var e = EMBALSES[selEmb.getValue()];
  var aoi = ee.Geometry.Rectangle(e.aoi);
  var p = periodo();
  var c = compuesto(aoi, p.ini, p.fin);
  var def = CAPAS[selCapa.getValue()];
  mapa.layers().reset([ui.Map.Layer(def.fn(c.img).clip(aoi), def.vis, selCapa.getValue() + ' · ' + p.txt)]);
  dibujarLeyenda(def);
  info.setValue('Calculando…');
  c.n.evaluate(function (n) {
    info.setValue(n + ' imagen(es) Sentinel-2 en ' + p.txt + (n === 0 ? ' · sin datos: prueba otro periodo' : ' · nubes y sombras enmascaradas'));
  });
}

function serieEnPunto(pt) {
  var e = EMBALSES[selEmb.getValue()];
  var aoi = ee.Geometry.Rectangle(e.aoi);
  var nMeses = (hoy.getFullYear() - 2024) * 12 + hoy.getMonth() + 1;
  var col = ee.ImageCollection.fromImages(ee.List.sequence(0, nMeses - 1).map(function (i) {
    var d0 = ee.Date('2024-01-01').advance(i, 'month');
    var c = compuesto(aoi, d0, d0.advance(1, 'month')).img;
    return c.select('ndti').updateMask(c.select('ndwi').gt(0)).set('system:time_start', d0.millis());
  }));
  grafica.clear();
  grafica.add(ui.Label('NDTI mensual en el punto (mediana en 60 m)', estilo.eti));
  grafica.add(ui.Chart.image.series({imageCollection: col, region: pt.buffer(60), reducer: ee.Reducer.median(), scale: 10})
    .setOptions({legend: {position: 'none'}, colors: ['b5832a'], pointSize: 4, lineWidth: 1.5,
                 vAxis: {title: 'NDTI (más alto = más turbia)'}, hAxis: {format: 'MMM yyyy'}, height: 220}));
}

mapa.onClick(function (c) { serieEnPunto(ee.Geometry.Point([c.lon, c.lat])); });
selEmb.onChange(function (v) { var e = EMBALSES[v]; mapa.setCenter(e.centro[0], e.centro[1], e.zoom); actualizar(); });
[chkReciente, selAnio, selMes, selCapa].forEach(function (w) { w.onChange(actualizar); });

ui.root.clear();
ui.root.add(ui.SplitPanel(panel, mapa));
mapa.setCenter(EMBALSES['Amaní (Central Miel I)'].centro[0], EMBALSES['Amaní (Central Miel I)'].centro[1], 12);
actualizar();
