"""
cost_matrix.py
---------
Network-based OD cost matrix calculation.
"""

IMPEDANCE_DISTANCE = "Travel Distance"
IMPEDANCE_TIME = "Travel Time"

#Awal disini

from dataclasses import dataclass

import numpy as np
from qgis.PyQt.QtCore import QVariant
from qgis.analysis import (
    QgsGraphAnalyzer, QgsGraphBuilder, QgsNetworkDistanceStrategy,
    QgsNetworkSpeedStrategy, QgsVectorLayerDirector,
)
from qgis.core import (
    QgsFeature, QgsFeedback, QgsField, QgsFields, QgsGeometry,
    QgsMemoryProviderUtils, QgsWkbTypes,
)

from .utils import (
    InputError, add_warning, clean_text, log_info, meters_per_map_unit,
    preview, to_float, validate_field,
)

IMPEDANCE_DISTANCE = "Travel Distance"
IMPEDANCE_TIME = "Travel Time"

# Cost runs from facility to demand, in meters (Travel Distance) or minutes
# (Travel Time). The off-network snapping distance is not added to the cost.

# Points farther than this from any road are treated as "not located"
# (the same role as the search tolerance in ArcGIS Network Analyst)
DEFAULT_SNAP_TOLERANCE_M = 5000.0

# Internal direction codes written to the prepared road layer
_FORWARD, _BACKWARD, _BOTH = "F", "B", "D"
_SPEED_INDEX, _DIRECTION_INDEX = 0, 1


@dataclass
class ODResult:
    facility_index: np.ndarray   # position in the facility PointData
    demand_index: np.ndarray     # position in the demand PointData
    cost: np.ndarray             # meters or minutes
    unit: str                    # 'm' or 'min'
    facility_located: np.ndarray
    demand_located: np.ndarray


def _direction_lookup(forward_value, backward_value, both_value):
    entries = [(forward_value, _FORWARD, "forward"),
               (backward_value, _BACKWARD, "backward"),
               (both_value, _BOTH, "both directions")]
    lookup = {}
    for text, code, label in entries:
        key = clean_text(text).casefold()
        if not key:
            continue
        if key in lookup:
            raise InputError("Direction values must be different from each "
                             f"other (check the '{label}' value).")
        lookup[key] = code
    if not lookup:
        raise InputError("A direction field is selected. Fill at least one "
                         "direction value, or clear the direction field.")
    return lookup


def prepare_road_layer(road_layer, is_travel_time, direction_field,
                       forward_value, backward_value, both_value,
                       speed_field, default_speed, progress, warnings):
    """
    Copy the road lines into a memory layer with two clean attributes:
    speed (km/h, always > 0) and direction code.

    QgsNetworkSpeedStrategy can return an infinite cost for NULL or zero
    speed values, so they are replaced by the default speed here.
    Direction matching ignores case and surrounding spaces.
    """
    direction_index = validate_field(road_layer, direction_field, "direction",
                                     numeric=False, required=False)
    speed_index = -1
    if is_travel_time:
        if default_speed is None or default_speed <= 0:
            raise InputError("The default speed must be greater than 0.")
        speed_index = validate_field(road_layer, speed_field, "speed",
                                     required=False)
    lookup = None
    if direction_index >= 0:
        lookup = _direction_lookup(forward_value, backward_value, both_value)

    fields = QgsFields()
    fields.append(QgsField("spd", QVariant.Double))
    fields.append(QgsField("dir", QVariant.String))
    memory = QgsMemoryProviderUtils.createMemoryLayer(
        "e2sfca_roads", fields, QgsWkbTypes.MultiLineString, road_layer.crs())

    total = road_layer.featureCount()
    batch, count = [], 0
    default_speeds = matched = 0
    unmatched = set()

    for position, source in enumerate(road_layer.getFeatures()):
        progress.step(position, total, every=500)
        if not source.hasGeometry() or source.geometry().isEmpty():
            continue
        speed = float(default_speed or 1.0)
        if speed_index >= 0:
            value = to_float(source[speed_index])
            if value is None or value <= 0:
                default_speeds += 1
            else:
                speed = value
        code = _BOTH
        if lookup is not None:
            text = clean_text(source[direction_index])
            found = lookup.get(text.casefold())
            if found is None:
                if text:
                    unmatched.add(text)
            else:
                code = found
                matched += 1
        geometry = QgsGeometry(source.geometry())
        geometry.convertToMultiType()
        feature = QgsFeature(fields)
        feature.setGeometry(geometry)
        feature.setAttributes([speed, code])
        batch.append(feature)
        count += 1
        if len(batch) >= 5000:
            memory.dataProvider().addFeatures(batch)
            batch = []
    if batch:
        memory.dataProvider().addFeatures(batch)

    if count == 0:
        raise InputError("The road network has no usable line geometry.")
    if default_speeds:
        add_warning(warnings,
                    f"{default_speeds} road segment(s) have an empty or <= 0 "
                    f"speed; default speed {default_speed:g} km/h was used.")
    if lookup is not None:
        if matched == 0:
            add_warning(warnings,
                        "No road matches the direction values: all roads are "
                        "treated as two-way. Check the direction settings.")
        elif unmatched:
            add_warning(warnings,
                        "Direction values not listed in the settings are "
                        f"treated as two-way: {preview(sorted(unmatched))}")
    memory.updateExtents()
    return memory


def build_graph(prepared_roads, points, is_travel_time, default_speed,
                topology_tolerance, progress):
    """Build the graph and return (graph, snapped_points)."""
    meters_per_unit = meters_per_map_unit(prepared_roads.crs())
    director = QgsVectorLayerDirector(
        prepared_roads,
        _DIRECTION_INDEX, _FORWARD, _BACKWARD, _BOTH,
        QgsVectorLayerDirector.DirectionBoth)

    if is_travel_time:
        # speed (km/h) * factor = map units per second -> cost in seconds
        to_units_per_second = (1000.0 / 3600.0) / meters_per_unit
        strategy = QgsNetworkSpeedStrategy(
            _SPEED_INDEX, float(default_speed), to_units_per_second)
    else:
        strategy = QgsNetworkDistanceStrategy()   # cost in map units
    director.addStrategy(strategy)

    # "NONE" = planar length in the projected CRS (no ellipsoidal measure)
    builder = QgsGraphBuilder(prepared_roads.crs(), True,
                              float(topology_tolerance), "NONE")

    child = QgsFeedback()

    def forward_progress(value):
        # Must not raise: this runs inside a Qt signal called from C++
        parent = progress.feedback
        if parent is not None:
            parent.setProgress(progress.start +
                               (progress.end - progress.start) * value / 100.0)
            if parent.isCanceled():
                child.cancel()

    child.progressChanged.connect(forward_progress)
    snapped = director.makeGraph(builder, points, child)
    progress.check()
    graph = builder.takeGraph()
    if graph.vertexCount() == 0:
        raise InputError("The road network graph is empty.")
    return graph, snapped


def _snap_points(points, snapped, graph, tolerance_m, meters_per_unit):
    """Vertex index per snapped point (-1 = not located) and snap distance."""
    vertices, distances = [], []
    for original, tied in zip(points, snapped):
        distance = original.distance(tied) * meters_per_unit
        vertex = graph.findVertex(tied)
        if tolerance_m is not None and distance > tolerance_m:
            vertex = -1
        vertices.append(vertex)
        distances.append(distance)
    return vertices, distances


def _report_unlocated(vertices, data, label, tolerance_m, warnings,
                      population=False):
    bad = [i for i, v in enumerate(vertices) if v < 0]
    if not bad:
        return
    extra = ""
    if population:
        extra = f" (population {data.values[bad].sum():,.0f})"
    limit = "" if tolerance_m is None else f" within {tolerance_m:g} m of a road"
    add_warning(warnings,
                f"{len(bad)} {label} point(s){extra} could not be located on "
                f"the network{limit}: {preview(data.ids[i] for i in bad)}")


def _no_pairs_message(located_facilities, located_demand, cutoff, unit):
    if located_facilities == 0 or located_demand == 0:
        missing = []
        if located_facilities == 0:
            missing.append("facility")
        if located_demand == 0:
            missing.append("population")
        return ("The OD matrix is empty: no " + " and no ".join(missing) +
                " point is located on the network. Check the network coverage, "
                "the CRS, and the distance of the points from the roads.")
    return (f"The OD matrix is empty: {located_facilities} facility and "
            f"{located_demand} population point(s) are located, but no pair is "
            f"within the cut-off of {cutoff:g} {unit}. Increase the cut-off, or "
            "check the direction settings and network connectivity (lines must "
            "share vertices at intersections).")


def calculate_od_cost_matrix(road_layer, facilities, demand, is_travel_time,
                             cutoff, direction_field="", forward_value="",
                             backward_value="", both_value="", speed_field="",
                             default_speed=30.0,
                             snap_tolerance_m=DEFAULT_SNAP_TOLERANCE_M,
                             topology_tolerance=0.0, progress_prepare=None,
                             progress_graph=None, progress_solve=None,
                             warnings=None):
    """
    Shortest-path cost from every facility to every demand point, keeping
    only the pairs with cost <= cutoff.

    facilities / demand: utils.PointData in the road layer CRS.
    """
    warnings = [] if warnings is None else warnings
    unit = "min" if is_travel_time else "m"
    if cutoff is None or cutoff <= 0:
        raise InputError("The cut-off must be greater than 0.")

    roads = prepare_road_layer(
        road_layer, is_travel_time, direction_field, forward_value,
        backward_value, both_value, speed_field, default_speed,
        progress_prepare, warnings)
    meters_per_unit = meters_per_map_unit(roads.crs())

    fac_valid = [i for i, p in enumerate(facilities.points) if p is not None]
    dem_valid = [i for i, p in enumerate(demand.points) if p is not None]
    points = ([facilities.points[i] for i in fac_valid] +
              [demand.points[i] for i in dem_valid])

    graph, snapped = build_graph(roads, points, is_travel_time, default_speed,
                                 topology_tolerance, progress_graph)
    vertices, distances = _snap_points(points, snapped, graph,
                                       snap_tolerance_m, meters_per_unit)

    fac_vertex = [-1] * len(facilities.ids)
    dem_vertex = [-1] * len(demand.ids)
    for k, i in enumerate(fac_valid):
        fac_vertex[i] = vertices[k]
    for k, i in enumerate(dem_valid):
        dem_vertex[i] = vertices[len(fac_valid) + k]

    _report_unlocated(fac_vertex, facilities, "facility", snap_tolerance_m,
                      warnings)
    _report_unlocated(dem_vertex, demand, "population", snap_tolerance_m,
                      warnings, population=True)
    log_info(f"Largest snapping distance: {max(distances, default=0):.1f} m")

    fac_vertex = np.asarray(fac_vertex, dtype=np.int64)
    dem_vertex = np.asarray(dem_vertex, dtype=np.int64)
    located_fac = np.flatnonzero(fac_vertex >= 0)
    located_dem = np.flatnonzero(dem_vertex >= 0)

    fac_parts, dem_parts, cost_parts = [], [], []
    limit = cutoff * (1.0 + 1e-9)     # tolerate floating-point rounding
    cache = {}                        # facilities sharing one vertex
    if located_dem.size:
        for count, i in enumerate(located_fac):
            progress_solve.check()
            origin = int(fac_vertex[i])
            if origin not in cache:
                _, costs = QgsGraphAnalyzer.dijkstra(graph, origin, 0)
                costs = np.asarray(costs, dtype=float)[dem_vertex[located_dem]]
                if is_travel_time:
                    costs = costs / 60.0                  # seconds -> minutes
                else:
                    costs = costs * meters_per_unit       # map units -> meters
                keep = np.isfinite(costs) & (costs <= limit)
                cache[origin] = (located_dem[keep],
                                 np.minimum(costs[keep], cutoff))
            reached, costs = cache[origin]
            fac_parts.append(np.full(reached.size, i, dtype=np.int64))
            dem_parts.append(reached)
            cost_parts.append(costs)
            progress_solve.update((count + 1) / located_fac.size)

    if not cost_parts or sum(c.size for c in cost_parts) == 0:
        raise InputError(_no_pairs_message(located_fac.size, located_dem.size,
                                           cutoff, unit))

    result = ODResult(
        np.concatenate(fac_parts), np.concatenate(dem_parts),
        np.concatenate(cost_parts), unit,
        fac_vertex >= 0, dem_vertex >= 0)

    lonely_fac = np.setdiff1d(located_fac, result.facility_index)
    lonely_dem = np.setdiff1d(located_dem, result.demand_index)
    if lonely_fac.size:
        add_warning(warnings,
                    f"{lonely_fac.size} located facility point(s) reach no "
                    f"population point within {cutoff:g} {unit}: "
                    f"{preview(facilities.ids[i] for i in lonely_fac)}")
    if lonely_dem.size:
        add_warning(warnings,
                    f"{lonely_dem.size} located population point(s) (population "
                    f"{demand.values[lonely_dem].sum():,.0f}) have no facility "
                    f"within {cutoff:g} {unit} (access = 0).")
    log_info(f"{result.cost.size} OD pairs; maximum cost "
             f"{result.cost.max():.3f} {unit}")
    return result