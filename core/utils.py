"""
utils.py
---------
Input validation and conversion of geometries to points.
"""

# Representative point methods for polygons
POINT_ON_SURFACE = "pointOnSurface"   # default: always inside the polygon
CENTROID = "centroid"                 # geometric center, may fall outside the polygon


class InputError(Exception):
    """Input data error that must be fixed by the user."""


#Awal disini
import csv
import math
import os
import re
import shutil
import tempfile
from dataclasses import dataclass

import numpy as np
from qgis.PyQt.QtCore import QVariant
from qgis.core import (
    Qgis, QgsCoordinateReferenceSystem, QgsCoordinateTransform, QgsCsException,
    QgsFeature, QgsField, QgsFields, QgsGeometry, QgsMessageLog, QgsPointXY,
    QgsProcessingUtils, QgsProject, QgsUnitTypes, QgsVectorFileWriter,
    QgsVectorLayer, QgsWkbTypes,
)

LOG_TAG = "E2SFCA"

# Representative point methods for polygons
POINT_ON_SURFACE = "pointOnSurface"   # default: always inside the polygon
CENTROID = "centroid"                 # geometric center, may fall outside the polygon

DRIVER_GPKG = "GPKG"
DRIVER_SHP = "ESRI Shapefile"

# Shapefiles cannot reliably store NULL, so empty results use these codes
SHP_NULL_CODES = {
    "SAI_E2SFCA": -9999.0,   # population 0: not assessed
    "A_SCL": -9999.0,
    "A_CLS": 0,              # not classified (valid classes start at 1)
    "UNDERSRV": -1,          # not assessed
}

SHP_SIDECARS = (".shp", ".shx", ".dbf", ".prj", ".cpg", ".qpj", ".qix",
                ".sbn", ".sbx")


class InputError(Exception):
    """Input data error that must be fixed by the user."""


class CanceledError(Exception):
    """Raised internally when the user cancels the process."""


# ======================================================================
# MESSAGES & PROGRESS
# ======================================================================
def log_info(text):
    QgsMessageLog.logMessage(str(text), LOG_TAG, Qgis.Info)


def add_warning(warnings, text):
    """Collect a warning for the dialog and write it to the QGIS log."""
    warnings.append(text)
    QgsMessageLog.logMessage(str(text), LOG_TAG, Qgis.Warning)


class ProgressRange:
    """Map a 0..1 fraction of one stage onto a part of the progress bar."""

    def __init__(self, feedback, start, end):
        self.feedback = feedback
        self.start = float(start)
        self.end = float(end)

    def check(self):
        if self.feedback is not None and self.feedback.isCanceled():
            raise CanceledError()

    def update(self, fraction):
        """Report progress, then stop if the user has canceled. Emitting the
        progress also lets the dialog process its pending UI events."""
        if self.feedback is not None:
            fraction = min(max(float(fraction), 0.0), 1.0)
            self.feedback.setProgress(
                self.start + (self.end - self.start) * fraction)
        self.check()

    def step(self, index, total, every=100):
        """Call inside loops; updates every `every` items and at the end."""
        if index % every == 0 or index + 1 == total:
            self.update((index + 1) / max(total, 1))


def preview(items, limit=10):
    items = [str(i) for i in items]
    return ", ".join(items[:limit]) + (" ..." if len(items) > limit else "")


# ======================================================================
# VALUES
# ======================================================================
def is_null(value):
    if value is None:
        return True
    return isinstance(value, QVariant) and value.isNull()


def to_float(value):
    """Finite float, or None when the value is empty or not numeric."""
    if is_null(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def clean_text(value):
    """Stripped text ('' for NULL). Whole floats lose the '.0' suffix."""
    if is_null(value):
        return ""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(value).strip()


# ======================================================================
# VALIDATION
# ======================================================================
def validate_layer(layer, label, geometry_types):
    if layer is None:
        raise InputError(f"Select the {label} layer.")
    if not isinstance(layer, QgsVectorLayer) or not layer.isValid():
        raise InputError(f"The {label} layer is not a valid vector layer.")
    if layer.geometryType() not in geometry_types:
        raise InputError(f"The {label} layer has an unsupported geometry type.")
    if layer.featureCount() == 0:
        raise InputError(f"The {label} layer has no features.")


def validate_field(layer, field_name, label, numeric=True, required=True):
    """Return the field index, or -1 for an empty optional field."""
    if not field_name:
        if required:
            raise InputError(f"Select the {label} field.")
        return -1
    index = layer.fields().indexFromName(field_name)
    if index < 0:
        raise InputError(
            f"Field '{field_name}' ({label}) is not in layer '{layer.name()}'.")
    if numeric and not layer.fields()[index].isNumeric():
        raise InputError(f"The {label} field '{field_name}' must be numeric.")
    return index


def validate_crs(road_layer, facility_layer, population_layer, warnings):
    """All layers need a CRS and the road network CRS must be projected."""
    for label, layer in (("road network", road_layer),
                         ("facility", facility_layer),
                         ("population", population_layer)):
        if not layer.crs().isValid():
            raise InputError(
                f"The {label} layer has no coordinate reference system. "
                "Define its CRS first.")
    crs = road_layer.crs()
    if crs.isGeographic():
        raise InputError(
            f"The road network CRS ({crs.authid()}) is geographic. Reproject "
            "the road layer to a projected CRS (e.g. the local UTM zone).")
    if crs.authid() == "EPSG:3857":
        add_warning(warnings,
                    "The road network uses Web Mercator (EPSG:3857), which "
                    "distorts distances. A UTM zone is recommended.")
    for label, layer in (("Facility", facility_layer),
                         ("Population", population_layer)):
        if layer.crs() != crs:
            add_warning(warnings,
                        f"{label} layer CRS ({layer.crs().authid()}) differs "
                        f"from the road CRS ({crs.authid()}); points were "
                        "reprojected in memory (input data unchanged).")


def meters_per_map_unit(crs):
    factor = QgsUnitTypes.fromUnitToUnitFactor(
        crs.mapUnits(), QgsUnitTypes.DistanceMeters)
    if crs.mapUnits() == QgsUnitTypes.DistanceUnknownUnit or factor <= 0:
        raise InputError(
            f"The linear unit of CRS {crs.authid()} cannot be determined.")
    return float(factor)


# ======================================================================
# REPROJECTION & REPRESENTATIVE POINTS
# ======================================================================
def make_transform(source_crs, target_crs):
    """Coordinate transform using the project's datum transform settings,
    or None when both CRS are equal."""
    if source_crs == target_crs:
        return None
    transform = QgsCoordinateTransform(
        source_crs, target_crs, QgsProject.instance().transformContext())
    if not transform.isValid():
        raise InputError(
            f"Cannot transform {source_crs.authid()} to {target_crs.authid()}.")
    return transform


def reproject_geometry(geometry, transform):
    """Return a reprojected copy, or None when the transformation fails."""
    result = QgsGeometry(geometry)
    if transform is None:
        return result
    try:
        if result.transform(transform) != 0:
            return None
    except QgsCsException:
        return None
    return result


def representative_point(geometry, method=POINT_ON_SURFACE):
    """Return (QgsPointXY or None, is_multi_part_point)."""
    if geometry is None or geometry.isNull() or geometry.isEmpty():
        return None, False

    if geometry.type() == QgsWkbTypes.PointGeometry:
        if geometry.isMultipart():
            parts = geometry.asMultiPoint()
            if not parts:
                return None, False
            return QgsPointXY(parts[0]), len(parts) > 1
        return QgsPointXY(geometry.asPoint()), False

    shape = geometry
    if not shape.isGeosValid():
        repaired = shape.makeValid()
        if not repaired.isNull() and not repaired.isEmpty():
            shape = repaired

    point = (shape.centroid() if method == CENTROID
             else shape.pointOnSurface())
    if point.isNull() or point.isEmpty():
        return None, False
    return QgsPointXY(point.asPoint()), False


# ======================================================================
# STANDARDIZED POINT DATA
# ======================================================================
@dataclass
class PointData:
    """Standardized supply or demand data, aligned by position."""
    ids: list            # unique text IDs
    values: np.ndarray   # capacity (S) or population (P)
    points: list         # QgsPointXY in the road CRS, None if unavailable
    features: list       # original QgsFeature objects (original geometry)


def prepare_points(layer, value_field, id_field, target_crs, method, kind,
                   progress, warnings):
    """
    Read a facility or population layer into PointData.

    kind='facility'   : empty/<=0 capacity -> 1.0; no capacity field -> all 1.0
    kind='population' : empty/negative population -> 0.0
    Without an ID field, the QGIS feature ID is used.
    """
    is_facility = kind == "facility"
    label = "facility" if is_facility else "population"
    value_index = validate_field(
        layer, value_field,
        "facility capacity" if is_facility else "population",
        required=not is_facility)
    id_index = validate_field(layer, id_field, f"{label} ID",
                              numeric=False, required=False)
    if is_facility and value_index < 0:
        add_warning(warnings, "No capacity field selected: every facility "
                              "capacity is set to 1.")

    transform = make_transform(layer.crs(), target_crs)
    total = layer.featureCount()
    ids, values, points, features = [], [], [], []
    seen, duplicates = set(), []
    empty_ids = replaced = multi = 0
    no_point = []

    for position, feature in enumerate(layer.getFeatures()):
        identifier = (clean_text(feature[id_index]) if id_index >= 0
                      else str(feature.id()))
        if not identifier:
            empty_ids += 1
        elif identifier in seen:
            duplicates.append(identifier)
        seen.add(identifier)

        value = to_float(feature[value_index]) if value_index >= 0 else None
        if is_facility:
            if value is None or value <= 0:
                if value_index >= 0:
                    replaced += 1
                value = 1.0
        elif value is None or value < 0:
            replaced += 1
            value = 0.0

        point = None
        if feature.hasGeometry():
            geometry = reproject_geometry(feature.geometry(), transform)
            if geometry is not None:
                point, is_multi = representative_point(geometry, method)
                multi += int(is_multi)
        if point is None:
            no_point.append(identifier)

        ids.append(identifier)
        values.append(value)
        points.append(point)
        features.append(QgsFeature(feature))
        progress.step(position, total)

    if not ids:
        raise InputError(f"The {label} layer has no features.")
    if empty_ids:
        raise InputError(f"{empty_ids} {label} ID value(s) are empty.")
    if duplicates:
        raise InputError(f"{label.capitalize()} IDs are not unique: "
                         f"{preview(sorted(set(duplicates)))}")
    if all(p is None for p in points):
        raise InputError(f"No usable geometry in the {label} layer.")
    if no_point:
        add_warning(warnings,
                    f"{len(no_point)} {label} feature(s) have no usable "
                    f"geometry and cannot be routed: {preview(no_point)}")
    if multi:
        add_warning(warnings,
                    f"{multi} multipoint {label} feature(s): only the first "
                    "part was used.")
    if replaced:
        rule = ("empty or <= 0 capacity value(s) replaced by 1" if is_facility
                else "empty or negative population value(s) treated as 0")
        add_warning(warnings, f"{replaced} {rule}.")

    values = np.asarray(values, dtype=float)
    if not is_facility and values.sum() <= 0:
        raise InputError("Total population is 0. Check the population field.")
    log_info(f"{len(ids)} {label} features; total value {values.sum():.2f}")
    return PointData(ids, values, points, features)


# ======================================================================
# OUTPUT PATHS
# ======================================================================
def resolve_output_path(path):
    """Return (absolute_path, driver, is_temporary)."""
    path = (path or "").strip()
    if not path:
        return (QgsProcessingUtils.generateTempFilename("E2SFCA_Result.gpkg"),
                DRIVER_GPKG, True)
    path = os.path.abspath(os.path.expanduser(path))
    extension = os.path.splitext(path)[1].lower()
    if not extension:
        path, extension = path + ".gpkg", ".gpkg"
    if extension not in (".gpkg", ".shp"):
        raise InputError("The output must be a GeoPackage (.gpkg) or an "
                         "ESRI Shapefile (.shp).")
    if not os.path.isdir(os.path.dirname(path)):
        raise InputError(
            f"The output folder does not exist:\n{os.path.dirname(path)}")
    driver = DRIVER_GPKG if extension == ".gpkg" else DRIVER_SHP
    return path, driver, False


def layer_source_path(layer):
    return layer.source().split("|")[0]


def ensure_not_input(paths, layers):
    """Refuse to overwrite a file that is one of the inputs."""
    def key(p):
        return os.path.normcase(os.path.realpath(p))

    sources = {key(layer_source_path(layer)) for layer in layers
               if os.path.isfile(layer_source_path(layer))}
    for path in paths:
        if path and key(path) in sources:
            raise InputError("The output would overwrite an input file:\n"
                             f"{path}\nChoose another file name.")


# ======================================================================
# FIELD NAMES & SCHEMA
# ======================================================================
def sanitize_shp_field_names(names, reserved=()):
    """
    Names valid for a Shapefile: [A-Za-z0-9_], <= 10 characters, unique
    (case-insensitive). `reserved` names are never given to other fields.
    """
    used = {n.upper() for n in reserved}
    result = []
    for name in names:
        base = re.sub(r"[^A-Za-z0-9_]", "_", name) or "FIELD"
        candidate, counter = base[:10], 0
        while candidate.upper() in used:
            counter += 1
            suffix = str(counter)
            candidate = base[:10 - len(suffix)] + suffix
        used.add(candidate.upper())
        result.append(candidate)
    return result


def make_field(name, kind, length=254):
    """kind: 'double', 'int', or 'text'."""
    if kind == "double":
        return QgsField(name, QVariant.Double, "double", 24, 15)
    if kind == "int":
        return QgsField(name, QVariant.Int, "integer", 10)
    return QgsField(name, QVariant.String, "string", length)


def _source_schema(source_fields, result_names, driver, warnings):
    """Original fields to keep -> (list of (index, QgsField, as_text))."""
    taken = {n.upper() for n in result_names}
    kept, replaced = [], []
    for index, field in enumerate(source_fields):
        if field.name().upper() in taken:
            replaced.append(field.name())
            continue
        kept.append((index, QgsField(field), False))
    if replaced:
        add_warning(warnings, "Original field(s) replaced by result fields in "
                              f"the output: {preview(replaced)}")

    if driver == DRIVER_GPKG:
        # 'fid' is the GeoPackage primary key; keep source values elsewhere
        used = taken | {f.name().upper() for _, f, _ in kept}
        for _, field, _ in kept:
            if field.name().lower() == "fid":
                name, counter = "src_fid", 1
                while name.upper() in used:
                    counter += 1
                    name = f"src_fid{counter}"
                field.setName(name)
                used.add(name.upper())
        return kept

    names = [f.name() for _, f, _ in kept]
    new_names = sanitize_shp_field_names(names, reserved=result_names)
    renamed = [f"{a} -> {b}" for a, b in zip(names, new_names) if a != b]
    if renamed:
        add_warning(warnings, "Field names adjusted for Shapefile: "
                              f"{preview(renamed)}")
    supported = (QVariant.Int, QVariant.UInt, QVariant.LongLong,
                 QVariant.ULongLong, QVariant.Double, QVariant.String,
                 QVariant.Date)
    adjusted = []
    for (index, field, _), name in zip(kept, new_names):
        if field.type() in supported:
            field.setName(name)
            adjusted.append((index, field, False))
        else:
            adjusted.append((index, make_field(name, "text"), True))
    return adjusted


# ======================================================================
# WRITING
# ======================================================================
def _write_vector(path, driver, layer_name, fields, wkb_type, crs, rows,
                  progress, total, new_file=True):
    """Write rows of (geometry or None, attribute list) to a dataset."""
    options = QgsVectorFileWriter.SaveVectorOptions()
    options.driverName = driver
    options.layerName = layer_name
    options.fileEncoding = "UTF-8"
    options.actionOnExistingFile = (
        QgsVectorFileWriter.CreateOrOverwriteFile if new_file
        else QgsVectorFileWriter.CreateOrOverwriteLayer)
    writer = QgsVectorFileWriter.create(
        path, fields, wkb_type, crs,
        QgsProject.instance().transformContext(), options)
    try:
        if writer.hasError() != QgsVectorFileWriter.NoError:
            raise InputError(
                f"Cannot create the output file:\n{writer.errorMessage()}")
        for position, (geometry, attributes) in enumerate(rows):
            feature = QgsFeature(fields)
            if geometry is not None:
                feature.setGeometry(geometry)
            feature.setAttributes(attributes)
            if not writer.addFeature(feature):
                raise RuntimeError(
                    f"Failed to write a feature: {writer.errorMessage()}")
            if progress is not None:
                progress.step(position, total)
    finally:
        del writer   # flush and close the file


def write_features(path, driver, layer_name, source_layer, features,
                   result_columns, progress, warnings, new_file=True):
    """
    Write the original features (original geometry, CRS, and attributes)
    plus result columns.

    result_columns: list of (name, kind, values); None or NaN means empty.
    """
    result_names = [c[0] for c in result_columns]
    schema = _source_schema(source_layer.fields(), result_names, driver,
                            warnings)
    fields = QgsFields()
    for _, field, _ in schema:
        fields.append(field)
    for name, kind, _ in result_columns:
        fields.append(make_field(name, kind))
    if fields.count() != len(schema) + len(result_columns):
        raise InputError("The output has duplicate field names. Rename the "
                         "duplicated fields in the input layer.")

    wkb_type = source_layer.wkbType()
    if driver == DRIVER_GPKG:
        wkb_type = QgsWkbTypes.multiType(wkb_type)
    coded = set()

    def convert(position, name, kind, value):
        if value is not None and isinstance(value, (float, np.floating)) \
                and math.isnan(value):
            value = None
        if value is None:
            if driver == DRIVER_SHP and name in SHP_NULL_CODES:
                coded.add(position)
                return SHP_NULL_CODES[name]
            return None
        if kind == "double":
            return float(value)
        if kind == "int":
            return int(value)
        return str(value)

    def rows():
        for position, feature in enumerate(features):
            geometry = None
            if feature.hasGeometry():
                geometry = QgsGeometry(feature.geometry())
                if QgsWkbTypes.isMultiType(wkb_type):
                    geometry.convertToMultiType()
            source = feature.attributes()
            attributes = []
            for index, _, as_text in schema:
                value = source[index]
                if as_text:
                    value = None if is_null(value) else str(
                        value.toString() if hasattr(value, "toString")
                        else value)
                attributes.append(value)
            for name, kind, values in result_columns:
                attributes.append(
                    convert(position, name, kind, values[position]))
            yield geometry, attributes

    _write_vector(path, driver, layer_name, fields, wkb_type,
                  source_layer.crs(), rows(), progress, len(features),
                  new_file)
    if coded:
        add_warning(warnings,
                    "Shapefile cannot store NULL: unassessed results of "
                    f"{len(coded)} feature(s) use the codes SAI_E2SFCA/A_SCL "
                    "= -9999, A_CLS = 0, UNDERSRV = -1.")


def write_gpkg_table(path, layer_name, columns, progress):
    """Append a non-spatial table to an existing GeoPackage.
    columns: list of (name, kind, values)."""
    fields = QgsFields()
    for name, kind, _ in columns:
        fields.append(make_field(name, kind))
    total = len(columns[0][2])
    rows = ((None, [c[2][i] for c in columns]) for i in range(total))
    _write_vector(path, DRIVER_GPKG, layer_name, fields, QgsWkbTypes.NoGeometry,
                  QgsCoordinateReferenceSystem(), rows, progress, total,
                  new_file=False)


def write_csv(path, columns, progress):
    total = len(columns[0][2])
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow([c[0] for c in columns])
        for i in range(total):
            writer.writerow([c[2][i] for c in columns])
            if progress is not None:
                progress.step(i, total, every=1000)


# ======================================================================
# STAGED SAVING
# ======================================================================
class StagedOutput:
    """
    Write into a staging folder, then move the files to the destination only
    after everything succeeded. A canceled or failed run therefore does not
    leave partial files or destroy an earlier output.
    """

    def __init__(self, target_dir):
        self.target_dir = target_dir
        self.directory = None

    def __enter__(self):
        try:
            self.directory = tempfile.mkdtemp(prefix=".e2sfca_",
                                              dir=self.target_dir)
        except OSError as error:
            raise InputError(f"Cannot write to the output folder:\n{error}")
        return self

    def __exit__(self, *args):
        shutil.rmtree(self.directory, ignore_errors=True)
        return False

    def path(self, file_name):
        return os.path.join(self.directory, file_name)

    def commit(self):
        try:
            produced = sorted(os.listdir(self.directory))
            # Remove old shapefile side files (e.g. a stale spatial index)
            for name in produced:
                stem, extension = os.path.splitext(name)
                if extension.lower() == ".shp":
                    for side in SHP_SIDECARS:
                        old = os.path.join(self.target_dir, stem + side)
                        if os.path.exists(old):
                            os.remove(old)
            for name in produced:
                os.replace(os.path.join(self.directory, name),
                           os.path.join(self.target_dir, name))
        except OSError as error:
            raise InputError(
                "The output file cannot be replaced. It may be open in QGIS "
                "or another program. Remove that layer or choose another file "
                f"name.\n{error}")