# -*- coding: utf-8 -*-
"""
pipeline.py
---------
Integration of the whole E2SFCA calculation:

    1. Input & CRS validation          (utils.py)
    2. Polygon/point -> point           (utils.py)
    3. Road network OD cost matrix      (cost_matrix.py)
    4. E2SFCA steps 1 & 2               (e2sfca.py)
    5. Write the output layer to file   (pipeline.py)
"""

import os
import time
from dataclasses import dataclass, field, fields
from typing import List, Optional

from qgis.core import Qgis, QgsMessageLog, QgsVectorLayer, QgsWkbTypes

from . import cost_matrix, e2sfca, utils
from .utils import CanceledError, InputError, POINT_ON_SURFACE, ProgressRange


# Settings from the .pyt reference that have no widget in the .ui yet
FACILITY_ID_FIELD = ""        # empty = feature ID
POPULATION_ID_FIELD = ""      # empty = feature ID
SCALE = 10000.0               # A_SCL = A * SCALE
DO_CLASSIFICATION = False     # True adds A_CLS and UNDERSRV
CLASS_METHOD = e2sfca.CLASS_NATURAL_BREAKS
N_CLASSES = 5
MANUAL_BREAKS = ""            # for the manual method, e.g. "1;2;5"
UNDERSERVED_THRESHOLD = 0.0   # underserved: A_SCL <= threshold
SNAP_TOLERANCE_M = cost_matrix.DEFAULT_SNAP_TOLERANCE_M
TOPOLOGY_TOLERANCE = 0.0      # road CRS units
SAVE_OD_PAIRS = False         # True also saves the OD pairs


@dataclass
class E2SFCAParams:
    facility_layer: object
    capacity_field: str
    population_layer: object
    population_field: str
    road_layer: object
    is_travel_time: bool = False
    direction_field: str = ""
    forward_value: str = ""
    backward_value: str = ""
    both_value: str = ""
    speed_field: str = ""
    default_speed: float = 30.0
    decay_function: str = ""      # empty = Gaussian
    beta: float = 3.0
    cutoff: float = 0.0           # meters or minutes
    point_method: str = ""        # empty = pointOnSurface
    output_path: str = ""         # empty = temporary file


@dataclass
class PipelineResult:
    output_path: str
    layer_name: str
    is_temporary: bool
    warnings: List[str] = field(default_factory=list)
    facility_output_path: str = ""       # facility results (R_J, POP_W, N_DM)
    facility_layer_name: str = ""
    od_output_path: str = ""
    od_pair_count: int = 0
    class_edges: Optional[list] = None
    underserved: Optional[dict] = None


def _validate(params, warnings):
    """Check everything that is cheap to check before processing starts."""
    point_or_polygon = (QgsWkbTypes.PointGeometry, QgsWkbTypes.PolygonGeometry)
    utils.validate_layer(params.facility_layer, "facility", point_or_polygon)
    utils.validate_layer(params.population_layer, "population",
                         point_or_polygon)
    utils.validate_layer(params.road_layer, "road network",
                         (QgsWkbTypes.LineGeometry,))
    utils.validate_field(params.population_layer, params.population_field,
                         "population")
    utils.validate_field(params.facility_layer, params.capacity_field,
                         "facility capacity", required=False)
    point_method = params.point_method or utils.POINT_ON_SURFACE
    if point_method not in (utils.POINT_ON_SURFACE, utils.CENTROID):
        raise InputError(f"Unknown point method: {point_method}")
    decay = params.decay_function or e2sfca.DECAY_GAUSSIAN
    if decay not in e2sfca.DECAY_FUNCTIONS:
        raise InputError(f"Unknown decay function: {decay}")
    if params.cutoff is None or params.cutoff <= 0:
        raise InputError("The cut-off must be greater than 0.")
    if decay == e2sfca.DECAY_EXPONENTIAL and params.beta <= 0:
        raise InputError("Beta must be greater than 0.")

    utils.validate_crs(params.road_layer, params.facility_layer,
                       params.population_layer, warnings)
    return float(params.cutoff), decay, point_method


def _output_names(params):
    path, driver, is_temporary = utils.resolve_output_path(params.output_path)
    stem = os.path.splitext(os.path.basename(path))[0]
    folder = os.path.dirname(path)
    layer_name = "E2SFCA_Result" if is_temporary else stem
    if driver == utils.DRIVER_GPKG:
        facility_path = path
        facility_layer = f"{layer_name}_facility"
        od_path = path
    else:
        facility_path = os.path.join(folder, f"{stem}_facility.shp")
        facility_layer = f"{stem}_facility"
        od_path = os.path.join(folder, f"{stem}_od.csv")
    inputs = [params.facility_layer, params.population_layer,
              params.road_layer]
    utils.ensure_not_input(
        [path, facility_path,
         od_path if SAVE_OD_PAIRS else None], inputs)
    return (path, driver, is_temporary, layer_name, facility_path,
            facility_layer, od_path)


def _run(params, feedback):
    warnings = []

    def stage(start, end):
        return ProgressRange(feedback, start, end)

    # 1. Validation
    stage(0, 2).update(0)
    cutoff, decay, point_method = _validate(params, warnings)
    (path, driver, is_temporary, layer_name, facility_path,
     facility_layer_name, od_path) = _output_names(params)

    # 2. Data preparation (read before any long processing)
    road_crs = params.road_layer.crs()
    facilities = utils.prepare_points(
        params.facility_layer, params.capacity_field,
        FACILITY_ID_FIELD, road_crs, point_method, "facility",
        stage(2, 6), warnings)
    demand = utils.prepare_points(
        params.population_layer, params.population_field,
        POPULATION_ID_FIELD, road_crs, point_method,
        "population", stage(6, 15), warnings)

    # 3. OD cost matrix
    od = cost_matrix.calculate_od_cost_matrix(
        params.road_layer, facilities, demand, params.is_travel_time,
        cutoff,
        direction_field=params.direction_field,
        forward_value=params.forward_value,
        backward_value=params.backward_value,
        both_value=params.both_value,
        speed_field=params.speed_field,
        default_speed=params.default_speed,
        snap_tolerance_m=SNAP_TOLERANCE_M,
        topology_tolerance=TOPOLOGY_TOLERANCE,
        progress_prepare=stage(15, 22), progress_graph=stage(22, 40),
        progress_solve=stage(40, 80), warnings=warnings)

    # 4. E2SFCA
    calculation = stage(80, 85)
    calculation.update(0)
    result = e2sfca.compute_e2sfca(
        od.facility_index, od.demand_index, od.cost, facilities.values,
        demand.values, cutoff, method=decay, beta=params.beta)
    scaled = e2sfca.scale_accessibility(result.a, SCALE)

    no_population = int(((result.pop_w <= 0) & od.facility_located).sum())
    if no_population:
        utils.add_warning(
            warnings, f"{no_population} located facility(ies) have no weighted "
                      "population in the Step 1 catchment (R_J = 0).")
    zero = (demand.values > 0) & (result.a == 0)
    if zero.any():
        utils.add_warning(
            warnings, f"{int(zero.sum())} populated demand feature(s) have no "
                      "access (SAI_E2SFCA = 0), population "
                      f"{demand.values[zero].sum():,.0f}.")
    not_assessed = int((demand.values <= 0).sum())
    if not_assessed:
        utils.add_warning(
            warnings, f"{not_assessed} feature(s) with population 0 are not "
                      "assessed (SAI_E2SFCA is empty).")

    demand_columns = [
        ("DM_ID", "text", demand.ids),
        ("DM_POP", "double", demand.values),
        ("SAI_E2SFCA", "double", result.a),
        ("A_SCL", "double", scaled),
        ("N_FC", "int", result.n_fc),
    ]

    edges = summary = None
    if DO_CLASSIFICATION:
        try:
            edges = e2sfca.class_edges(scaled, CLASS_METHOD,
                                       N_CLASSES, MANUAL_BREAKS)
        except ValueError as error:
            raise InputError(str(error))
        classes = e2sfca.classify(scaled, edges)
        flags = e2sfca.flag_underserved(scaled, UNDERSERVED_THRESHOLD)
        summary = e2sfca.underserved_summary(flags, demand.values)
        demand_columns += [
            ("A_CLS", "int", [int(c) if c > 0 else None for c in classes]),
            ("UNDERSRV", "int", [int(f) if f >= 0 else None for f in flags]),
        ]
        utils.add_warning(
            warnings, f"Underserved (A_SCL <= {UNDERSERVED_THRESHOLD:g}): "
                      f"{summary['areas']} feature(s), population "
                      f"{summary['population']:,.0f} of "
                      f"{summary['assessed_population']:,.0f} "
                      f"({summary['percent']:.1f}%).")
        edges = [float(e) for e in edges]
        utils.log_info(f"Class limits: {edges}")
    calculation.update(1)

    facility_columns = [
        ("FC_ID", "text", facilities.ids),
        ("FC_S", "double", facilities.values),
        ("R_J", "double", result.r),
        ("POP_W", "double", result.pop_w),
        ("N_DM", "int", result.n_dm),
    ]
    od_columns = None
    if SAVE_OD_PAIRS:
        od_columns = [
            ("FC_ID", "text", [facilities.ids[i] for i in od.facility_index]),
            ("DM_ID", "text", [demand.ids[i] for i in od.demand_index]),
            ("COST", "double", [float(c) for c in od.cost]),
            ("COST_UNIT", "text", [od.unit] * od.cost.size),
        ]

    # 5. Output
    with utils.StagedOutput(os.path.dirname(path)) as staged:
        main_file = staged.path(os.path.basename(path))
        # The demand layer is written first so that it is the default layer
        utils.write_features(
            main_file, driver, layer_name, params.population_layer,
            demand.features, demand_columns, stage(85, 93), warnings)
        is_gpkg = driver == utils.DRIVER_GPKG
        utils.write_features(
            main_file if is_gpkg
            else staged.path(os.path.basename(facility_path)),
            driver, facility_layer_name, params.facility_layer,
            facilities.features, facility_columns, stage(93, 96), warnings,
            new_file=not is_gpkg)
        if od_columns is not None:
            if is_gpkg:
                utils.write_gpkg_table(main_file, f"{layer_name}_od",
                                       od_columns, stage(96, 99))
            else:
                utils.write_csv(staged.path(os.path.basename(od_path)),
                                od_columns, stage(96, 99))
        stage(99, 99).update(1)   # last chance to cancel
        staged.commit()

    if feedback is not None:
        feedback.setProgress(100)

    return PipelineResult(
        output_path=path, layer_name=layer_name, is_temporary=is_temporary,
        warnings=list(dict.fromkeys(warnings)),
        facility_output_path=facility_path,
        facility_layer_name=facility_layer_name,
        od_output_path=od_path if SAVE_OD_PAIRS else "",
        od_pair_count=int(od.cost.size),
        class_edges=edges, underserved=summary)


def _log(text, level=Qgis.Info):
    QgsMessageLog.logMessage(text, utils.LOG_TAG, level)


def _describe(params):
    """One 'name = value' line per parameter, for the QGIS log."""
    lines = []
    for item in fields(params):
        value = getattr(params, item.name)
        if isinstance(value, QgsVectorLayer):
            value = value.name()
        lines.append(f"  {item.name} = {value!r}")
    return "\n".join(lines)


def run_e2sfca(params, feedback=None):
    """
    Run the complete analysis.

    Returns a PipelineResult, or None if the user canceled.
    Raises InputError for invalid input.
    """
    started = time.perf_counter()
    _log("E2SFCA parameters:\n" + _describe(params))
    try:
        result = _run(params, feedback)
    except CanceledError:
        _log("Process canceled by the user.", Qgis.Warning)
        return None
    _log(f"Finished in {time.perf_counter() - started:.1f} s: "
         f"{result.output_path}")
    return result
