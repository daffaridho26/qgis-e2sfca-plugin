# -*- coding: utf-8 -*-
"""Validasi input, penyiapan data, dan penulisan hasil E2SFCA."""

import math
import os
from dataclasses import dataclass, field

import numpy as np

from qgis.PyQt.QtCore import QVariant
from qgis.PyQt.QtGui import QColor
from qgis.core import (
    NULL,
    QgsClassificationQuantile,
    QgsFeature,
    QgsField,
    QgsFields,
    QgsGradientColorRamp,
    QgsGraduatedSymbolRenderer,
    QgsMemoryProviderUtils,
    QgsPointXY,
    QgsProcessingUtils,
    QgsProject,
    QgsProviderRegistry,
    QgsSymbol,
    QgsUnitTypes,
    QgsVectorFileWriter,
    QgsVectorLayer,
    QgsWkbTypes,
)

POINT_ON_SURFACE = "point_on_surface"
SCORE_FIELD = "SAI_E2SFCA"  
SCALED_FIELD = "SAI_10000"  # SAI dikalikan dengan 10000
COUNT_FIELD = "N_FC"
_RESULT_FIELDS = (SCORE_FIELD, SCALED_FIELD, COUNT_FIELD)
_STYLE_CLASSES = 5
RESULT_LAYER_NAME = "E2SFCA_result"

_DRIVERS = {".gpkg": "GPKG", ".shp": "ESRI Shapefile"}
_POINT_POLYGON = (QgsWkbTypes.PointGeometry, QgsWkbTypes.PolygonGeometry)


class InputError(Exception):
    """Kesalahan input yang pesannya ditampilkan kepada pengguna."""


@dataclass
class PointData:
    ids: list           # ID fitur QGIS (feature.id())
    points: list        # list[QgsPointXY], urutan sama dengan ids
    values: np.ndarray  # kapasitas atau populasi (float64)


@dataclass
class PreparedInputs:
    crs: object
    facilities: PointData
    demand: PointData
    warnings: list = field(default_factory=list)


@dataclass
class OutputResult:
    output_path: str    # path berkas hasil, dapat dimuat driver "ogr"
    layer_name: str
    is_temporary: bool
    warnings: list = field(default_factory=list)


# ----------------------------------------------------------------------
# Pembantu umum
# ----------------------------------------------------------------------
def _is_canceled(feedback):
    return feedback is not None and feedback.isCanceled()


def _set_progress(feedback, value):
    if feedback is not None:
        feedback.setProgress(value)


# ----------------------------------------------------------------------
# Validasi layer dan CRS
# ----------------------------------------------------------------------
def validate_layers(facility_layer, population_layer, road_layer):
    """Validasi ketiga layer. Mengembalikan CRS kerja."""
    specs = (
        ("Facility", facility_layer, _POINT_POLYGON, "Point or Polygon"),
        ("Population", population_layer, _POINT_POLYGON, "Point or Polygon"),
        ("Road", road_layer, (QgsWkbTypes.LineGeometry,), "Line"),
    )

    for label, layer, geometry_types, expected in specs:
        if not isinstance(layer, QgsVectorLayer) or not layer.isValid():
            raise InputError(f"{label} layer is not selected or is invalid.")
        if layer.geometryType() not in geometry_types:
            raise InputError(f"{label} layer must be of {expected} type.")
        if layer.featureCount() == 0:
            raise InputError(f"{label} layer has no features.")

    for label, layer, _, _ in specs:
        crs = layer.crs()
        if not crs.isValid():
            raise InputError(f"{label} layer has no valid CRS.")
        if crs.isGeographic():
            raise InputError(
                f"{label} layer uses a geographic CRS ({crs.authid()}). "
                "A projected CRS is required."
            )
        if crs.mapUnits() != QgsUnitTypes.DistanceMeters:
            raise InputError(
                f"{label} layer CRS ({crs.authid()}) does not use meters."
            )

    crs1 = facility_layer.crs()
    crs2 = population_layer.crs()
    crs3 = road_layer.crs()
    if not (crs1 == crs2 == crs3):
        details = "\n".join(
            f"- {label}: "
            f"{layer.crs().authid() or layer.crs().description() or 'custom CRS'}"
            for label, layer, _, _ in specs
        )
        raise InputError(
            "All input layers must use exactly the same CRS.\n" + details
        )

    return crs1


def _numeric_field_index(layer, field_name, label):
    idx = layer.fields().indexFromName(field_name) if field_name else -1
    if idx < 0:
        raise InputError(f"{label} field is not selected or does not exist.")
    if not layer.fields()[idx].isNumeric():
        raise InputError(f"{label} field '{field_name}' must be numeric.")
    return idx


# ----------------------------------------------------------------------
# Geometri dan atribut
# ----------------------------------------------------------------------
def _representative_point(feature, label, point_method):
    """Titik dipakai langsung; poligon dikonversi dengan pointOnSurface."""
    prefix = f"{label} feature ID {feature.id()}"
    geometry = feature.geometry()

    if geometry.isNull() or geometry.isEmpty():
        raise InputError(f"{prefix} has an empty geometry.")

    if geometry.type() == QgsWkbTypes.PolygonGeometry:
        if point_method != POINT_ON_SURFACE:
            raise InputError(f"Unsupported point method: {point_method}")
        if not geometry.isGeosValid():
            raise InputError(
                f"{prefix} has an invalid polygon geometry. "
                "Repair it (e.g. with 'Fix geometries') first."
            )
        surface = geometry.pointOnSurface()
        if surface.isNull() or surface.isEmpty():
            raise InputError(f"{prefix}: pointOnSurface failed.")
        point = QgsPointXY(surface.asPoint())
    elif geometry.isMultipart():
        parts = geometry.asMultiPoint()
        if len(parts) != 1:
            raise InputError(
                f"{prefix} is a MultiPoint with {len(parts)} points. "
                "Convert it to single parts first."
            )
        point = QgsPointXY(parts[0])
    else:
        point = QgsPointXY(geometry.asPoint())

    if not (math.isfinite(point.x()) and math.isfinite(point.y())):
        raise InputError(f"{prefix} has invalid coordinates.")
    return point


def _read_value(feature, idx, field_name, label):
    """Nilai wajib terisi, berhingga, dan tidak negatif."""
    prefix = f"{label} feature ID {feature.id()}, field '{field_name}'"
    raw = feature[idx]

    if raw is None or raw == NULL:
        raise InputError(f"{prefix}: value is NULL.")
    try:
        value = float(raw)
    except (TypeError, ValueError):
        raise InputError(f"{prefix}: value is not a number.")
    if not math.isfinite(value) or value < 0:
        raise InputError(f"{prefix}: value must be a finite number >= 0.")
    return value


def _extract_points(layer, field_name, label, point_method, feedback):
    idx = _numeric_field_index(layer, field_name, label)
    ids, points, values = [], [], []

    for feature in layer.getFeatures():
        if _is_canceled(feedback):
            return None
        points.append(_representative_point(feature, label, point_method))
        values.append(_read_value(feature, idx, field_name, label))
        ids.append(feature.id())

    if not ids:
        raise InputError(f"No features could be read from the {label} layer.")

    array = np.asarray(values, dtype=np.float64)
    if not np.any(array > 0):
        raise InputError(f"All values in {label} field '{field_name}' are zero.")

    return PointData(ids=ids, points=points, values=array)


def prepare_inputs(facility_layer, capacity_field,
                   population_layer, population_field,
                   road_layer, point_method=POINT_ON_SURFACE,
                   feedback=None):
    """Validasi dan ekstraksi data. Mengembalikan None jika dibatalkan."""
    _set_progress(feedback, 0)
    crs = validate_layers(facility_layer, population_layer, road_layer)

    facilities = _extract_points(
        facility_layer, capacity_field, "Facility", point_method, feedback)
    if facilities is None:
        return None
    _set_progress(feedback, 5)

    demand = _extract_points(
        population_layer, population_field, "Population",
        point_method, feedback)
    if demand is None:
        return None
    _set_progress(feedback, 10)

    warnings = []
    for label, data in (("facility", facilities), ("population", demand)):
        zero_count = int(np.count_nonzero(data.values == 0))
        if zero_count:
            warnings.append(f"{zero_count} {label} feature(s) have a value of 0.")

    return PreparedInputs(crs, facilities, demand, warnings)


# ----------------------------------------------------------------------
# Output
# ----------------------------------------------------------------------
def _normalized_path(path):
    return os.path.normcase(os.path.realpath(path))


def _source_path(layer):
    parts = QgsProviderRegistry.instance().decodeUri(
        layer.providerType(), layer.source())
    return parts.get("path", "")


def _output_driver(path, protected_layers):
    """Validasi path output dan kembalikan nama driver."""
    extension = os.path.splitext(path)[1].lower()
    if extension not in _DRIVERS:
        raise InputError("The output file must have a .gpkg or .shp extension.")

    directory = os.path.dirname(os.path.abspath(path))
    if not os.path.isdir(directory):
        raise InputError(f"The output folder does not exist:\n{directory}")

    # Untuk mencegah tumpang tindih berkas sumber input
    target = _normalized_path(path)
    for layer in protected_layers:
        source = _source_path(layer)
        if source and _normalized_path(source) == target:
            raise InputError(
                f"The output file cannot overwrite the source of '{layer.name()}'."
            )
    return _DRIVERS[extension]


def _build_result_layer(demand_layer, demand, scores, scaled_scores,
                        reachable_counts, name, feedback):
    """Layer perantara: atribut demand asli ditambah 3 field hasil."""
    expected = (len(demand.ids),)
    scores = np.asarray(scores, dtype=np.float64)
    scaled_scores = np.asarray(scaled_scores, dtype=np.float64)
    reachable_counts = np.asarray(reachable_counts)

    for array in (scores, scaled_scores, reachable_counts):
        if array.shape != expected:
            raise InputError(
                "The number of results does not match the demand features.")
        if not np.all(np.isfinite(array)):
            raise InputError("The calculation produced non-finite results.")

    result_by_id = {}
    for fid, score, scaled, count in zip(
            demand.ids, scores.tolist(), scaled_scores.tolist(),
            reachable_counts.tolist()):
        result_by_id[fid] = [float(score), float(scaled), int(count)]

    source_fields = demand_layer.fields()
    # Field hasil dari proses sebelumnya diganti agar tidak terduplikasi
    kept = [i for i in range(source_fields.count())
            if source_fields[i].name().upper() not in _RESULT_FIELDS]

    fields = QgsFields()
    for i in kept:
        fields.append(source_fields[i])
    fields.append(QgsField(SCORE_FIELD, QVariant.Double, "double", 24, 15))
    fields.append(QgsField(SCALED_FIELD, QVariant.Double, "double", 24, 15))
    fields.append(QgsField(COUNT_FIELD, QVariant.Int, "integer", 10))

    result_layer = QgsMemoryProviderUtils.createMemoryLayer(
        name, fields, demand_layer.wkbType(), demand_layer.crs())
    if not result_layer.isValid():
        raise RuntimeError("Failed to create the intermediate result layer.")

    features = []
    for source in demand_layer.getFeatures():
        if _is_canceled(feedback):
            return None
        if source.id() not in result_by_id:
            raise InputError("The population layer changed during processing.")
        target = QgsFeature(result_layer.fields())
        target.setGeometry(source.geometry())  # geometri asli
        target.setAttributes(
            [source[i] for i in kept] + result_by_id[source.id()])
        features.append(target)

    if len(features) != len(result_by_id):
        raise InputError("The population layer changed during processing.")

    ok, _ = result_layer.dataProvider().addFeatures(features)
    if not ok:
        raise RuntimeError("Failed to add features to the result layer.")
    result_layer.updateExtents()
    return result_layer


def _save_default_style(layer, path):
    """Simpan Graduated Renderer SAI_E2SFCA sebagai .qml pendamping.

    Mengembalikan True jika berhasil.
    """
    method = QgsClassificationQuantile()
    method.setLabelPrecision(8)  # A_i asli umumnya bernilai kecil

    renderer = QgsGraduatedSymbolRenderer(SCORE_FIELD)
    renderer.setSourceSymbol(QgsSymbol.defaultSymbol(layer.geometryType()))
    renderer.setClassificationMethod(method)
    renderer.updateClasses(layer, _STYLE_CLASSES)
    if not renderer.ranges():
        return False
    renderer.updateColorRamp(
        QgsGradientColorRamp(QColor("#fee8c8"), QColor("#b30000")))

    layer.setRenderer(renderer)
    _, saved = layer.saveNamedStyle(os.path.splitext(path)[0] + ".qml")
    return saved


def write_output(demand_layer, demand, scores, scaled_scores,
                 reachable_counts, output_path="",
                 protected_layers=(), warnings=None, feedback=None):
    """Simpan hasil ke .gpkg/.shp; path kosong menjadi GeoPackage sementara.

    Mengembalikan None jika dibatalkan.
    """
    _set_progress(feedback, 90)
    path = (output_path or "").strip()
    is_temporary = not path
    warnings = list(warnings or [])

    if is_temporary:
        path = QgsProcessingUtils.generateTempFilename(
            f"{RESULT_LAYER_NAME}.gpkg")
        name = RESULT_LAYER_NAME
        driver = "GPKG"
    else:
        driver = _output_driver(path, [demand_layer, *protected_layers])
        name = os.path.splitext(os.path.basename(path))[0]

    result_layer = _build_result_layer(
        demand_layer, demand, scores, scaled_scores,
        reachable_counts, name, feedback)
    if result_layer is None or _is_canceled(feedback):
        return None

    options = QgsVectorFileWriter.SaveVectorOptions()
    options.driverName = driver
    options.fileEncoding = "UTF-8"
    options.layerName = name
    options.feedback = feedback
    if driver == "GPKG":
        # Atribut 'fid' bawaan sumber tidak dipakai sebagai kunci utama
        options.layerOptions = ["FID=e2sfca_fid"]

    response = QgsVectorFileWriter.writeAsVectorFormatV3(
        result_layer, path, QgsProject.instance().transformContext(), options)
    if _is_canceled(feedback):
        return None  # berkas yang baru sebagian tertulis mungkin tersisa
    if response[0] != QgsVectorFileWriter.NoError:
        raise RuntimeError(f"Failed to write the output file: {response[1]}")

    saved_layer = QgsVectorLayer(path, name, "ogr")
    if not saved_layer.isValid():
        raise RuntimeError("The output was written but cannot be loaded.")

    if not _save_default_style(saved_layer, path):
        warnings.append(
            "The default graduated style could not be created or saved "
            "(for example, when all index values are NULL)."
        )

    if driver == "ESRI Shapefile":
        warnings.append(
            "Shapefile may shorten field names and limits decimal precision; "
            "use GeoPackage for exact score comparison."
        )

    _set_progress(feedback, 100)
    return OutputResult(path, name, is_temporary, warnings)