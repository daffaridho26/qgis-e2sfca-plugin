# -*- coding: utf-8 -*-
"""Pembentukan graf jaringan jalan dan matriks biaya fasilitas-demand."""

import math
from dataclasses import dataclass, field

import numpy as np

from qgis.PyQt.QtCore import QVariant
from qgis.analysis import (
    QgsGraphAnalyzer,
    QgsGraphBuilder,
    QgsNetworkDistanceStrategy,
    QgsNetworkSpeedStrategy,
    QgsVectorLayerDirector,
)
from qgis.core import (
    NULL,
    QgsFeature,
    QgsFeatureRequest,
    QgsFeedback,
    QgsField,
    QgsFields,
    QgsMemoryProviderUtils,
)

from .utils import InputError

IMPEDANCE_DISTANCE = "Distance (m)"
IMPEDANCE_TIME = "Travel Time (min)"

SNAP_WARNING_DISTANCE_M = 500.0  # hanya untuk peringatan, bukan batas snap

# Pengganti nilai arah yang dikosongkan agar tidak cocok dengan NULL
_UNUSED_DIRECTION = "__e2sfca_unused_{}__"


@dataclass
class CostMatrixResult:
    """Kedua matriks berukuran (jumlah_fasilitas, jumlah_demand).

    cost_fd[j, i]: biaya fasilitas j -> demand i  (dipakai Step 1)
    cost_df[j, i]: biaya demand i -> fasilitas j  (dipakai Step 2)
    Jika arah tidak didefinisikan, keduanya adalah objek yang sama.
    """
    cost_fd: np.ndarray
    cost_df: np.ndarray
    directed: bool
    warnings: list = field(default_factory=list)


# ----------------------------------------------------------------------
# Helper
# ----------------------------------------------------------------------
def _is_canceled(feedback):
    return feedback is not None and feedback.isCanceled()


def _set_progress(feedback, value):
    if feedback is not None:
        feedback.setProgress(value)


def _valid_speed(raw):
    """Kecepatan berupa float > 0, atau None jika tidak valid."""
    if raw is None or raw == NULL:
        return None
    try:
        speed = float(raw)
    except (TypeError, ValueError):
        return None
    return speed if math.isfinite(speed) and speed > 0 else None


def _attribute_text(raw):
    """Meniru konversi teks atribut yang dipakai director."""
    if raw is None or raw == NULL:
        return ""
    if isinstance(raw, bool):
        return "true" if raw else "false"
    if isinstance(raw, float) and raw.is_integer():
        return str(int(raw))
    return str(raw)


# ----------------------------------------------------------------------
# Pengaturan arah dan kecepatan
# ----------------------------------------------------------------------
def _field_index(layer, field_name, label):
    idx = layer.fields().indexFromName(field_name)
    if idx < 0:
        raise InputError(f"{label} field '{field_name}' does not exist.")
    return idx


def _direction_settings(road_layer, direction_field,
                        forward_value, backward_value, both_value):
    """Mengembalikan (indeks_field, forward, backward, both)."""
    if not direction_field:
        return -1, "", "", ""

    idx = _field_index(road_layer, direction_field, "Direction")
    values = [str(v or "").strip()
              for v in (forward_value, backward_value, both_value)]
    filled = [v for v in values if v]

    if not filled:
        raise InputError(
            "A direction field is selected, but no direction values are given."
        )
    if len(filled) != len(set(filled)):
        raise InputError("Direction values must be different from each other.")

    values = [v or _UNUSED_DIRECTION.format(i) for i, v in enumerate(values)]
    return (idx, *values)


def _check_road_attributes(road_layer, direction, speed_index, feedback):
    """Hitung ruas dengan arah tak dikenali atau kecepatan tak valid."""
    direction_index = direction[0]
    needed = [i for i in (direction_index, speed_index) if i >= 0]
    if not needed:
        return []

    request = QgsFeatureRequest()
    request.setFlags(QgsFeatureRequest.NoGeometry)
    request.setSubsetOfAttributes(needed)
    known_values = set(direction[1:])
    unknown_direction = invalid_speed = 0

    for road in road_layer.getFeatures(request):
        if _is_canceled(feedback):
            break
        if (direction_index >= 0
                and _attribute_text(road[direction_index]) not in known_values):
            unknown_direction += 1
        if speed_index >= 0 and _valid_speed(road[speed_index]) is None:
            invalid_speed += 1

    warnings = []
    if unknown_direction:
        warnings.append(
            f"{unknown_direction} road feature(s) have unrecognized or empty "
            "direction values and were treated as two-way."
        )
    if invalid_speed:
        warnings.append(
            f"{invalid_speed} road feature(s) have empty or invalid speed "
            "values; the default speed was used."
        )
    return warnings


# ----------------------------------------------------------------------
# Strategi biaya
# ----------------------------------------------------------------------
_SPEED_FIELD = "e2sfca_spd"
_KMH_TO_M_PER_MIN = 1000.0 / 60.0


def _prepare_network(road_layer, crs, direction, is_travel_time,
                     speed_index, default_speed, feedback):
    """Mengembalikan (layer_jaringan, direction, strategy), atau None.

    Mode waktu memakai salinan sementara dengan kecepatan yang selalu > 0.
    """
    if not is_travel_time:
        return road_layer, direction, QgsNetworkDistanceStrategy

    direction_index = direction[0]
    fields = QgsFields()
    if direction_index >= 0:
        fields.append(road_layer.fields()[direction_index])
    fields.append(QgsField(_SPEED_FIELD, QVariant.Double))
    new_speed_index = fields.count() - 1

    network = QgsMemoryProviderUtils.createMemoryLayer(
        "e2sfca_network", fields, road_layer.wkbType(), crs)
    if not network.isValid():
        raise RuntimeError("Failed to create the temporary network layer.")

    request = QgsFeatureRequest()
    request.setSubsetOfAttributes(
        [i for i in (direction_index, speed_index) if i >= 0])

    features = []
    for road in road_layer.getFeatures(request):
        if _is_canceled(feedback):
            return None
        if road.geometry().isNull() or road.geometry().isEmpty():
            continue

        speed = None
        if speed_index >= 0:
            speed = _valid_speed(road[speed_index])
        if speed is None:
            speed = float(default_speed)

        attributes = []
        if direction_index >= 0:
            attributes.append(road[direction_index])
        attributes.append(speed)

        copy = QgsFeature(network.fields())
        copy.setGeometry(road.geometry())
        copy.setAttributes(attributes)
        features.append(copy)

    ok, _ = network.dataProvider().addFeatures(features)
    if not ok:
        raise RuntimeError("Failed to fill the temporary network layer.")
    network.updateExtents()

    if direction_index >= 0:
        direction = (0, *direction[1:])

    # biaya (menit) = meter / (km/jam * 1000 / 60)
    def make_strategy():
        return QgsNetworkSpeedStrategy(
            new_speed_index, float(default_speed), _KMH_TO_M_PER_MIN)

    return network, direction, make_strategy

# ----------------------------------------------------------------------
# Graph
# ----------------------------------------------------------------------
def _build_graph(road_layer, crs, points, direction, strategy,
                 reverse, feedback, start, span):
    """Mengembalikan (graph, tied_points), atau None jika dibatalkan.

    reverse False: graf sesuai arah jalan (biaya fasilitas -> demand).
    reverse True : nilai forward dan backward ditukar, sehingga Dijkstra
                   dari fasilitas menghasilkan biaya demand -> fasilitas.
    """
    direction_index, forward, backward, both = direction
    direct_value, reverse_value = (
        (backward, forward) if reverse else (forward, backward))

    director = QgsVectorLayerDirector(
        road_layer,
        direction_index,
        direct_value,
        reverse_value,
        both,
        QgsVectorLayerDirector.DirectionBoth,
    )
    director.addStrategy(strategy)

    # Tanpa transformasi CRS; panjang diukur planimetrik ("NONE")
    builder = QgsGraphBuilder(crs, False, 0.0, "NONE")

    graph_feedback = None
    if feedback is not None:
        # Feedback terpisah agar progress director dipetakan ke rentang graf
        graph_feedback = QgsFeedback()

        def forward_progress(value):
            feedback.setProgress(start + span * value / 100.0)

        graph_feedback.progressChanged.connect(forward_progress)
        feedback.canceled.connect(graph_feedback.cancel)

    try:
        tied_points = director.makeGraph(builder, points, graph_feedback)
    finally:
        if graph_feedback is not None:
            feedback.canceled.disconnect(graph_feedback.cancel)

    if _is_canceled(feedback):
        return None

    graph = builder.graph()
    if graph.edgeCount() == 0:
        raise InputError("No network could be built from the road layer.")
    if len(tied_points) != len(points):
        raise RuntimeError("Not all points were returned by the graph builder.")
    return graph, tied_points


def _snap_warning(label, original_points, tied_points, vertices):
    distances = [
        original.distance(snapped)
        for original, snapped, vertex
        in zip(original_points, tied_points, vertices)
        if vertex >= 0
    ]
    far = [d for d in distances if d > SNAP_WARNING_DISTANCE_M]
    if not far:
        return None
    return (
        f"{len(far)} {label} point(s) were snapped farther than "
        f"{SNAP_WARNING_DISTANCE_M:.0f} m from the original location "
        f"(maximum {max(far):.1f} m). They were still included."
    )

def _point_warnings(facility_points, demand_points, tied_points, vertices):
    """Peringatan titik tak terhubung dan jarak snap jauh."""
    n_facility = len(facility_points)
    groups = (
        ("facility", facility_points,
         tied_points[:n_facility], vertices[:n_facility]),
        ("demand", demand_points,
         tied_points[n_facility:], vertices[n_facility:]),
    )
    warnings = []
    for label, originals, snapped, group_vertices in groups:
        unattached = sum(1 for v in group_vertices if v < 0)
        if unattached:
            warnings.append(
                f"{unattached} {label} point(s) could not be attached "
                "to the network."
            )
        message = _snap_warning(label, originals, snapped, group_vertices)
        if message:
            warnings.append(message)
    return warnings


def _dijkstra_matrix(graph, facility_vertices, demand_vertices, cutoff,
                     feedback, start, span):
    """Biaya terpendek dari tiap fasilitas ke tiap demand, (fasilitas, demand).

    dijkstra() menghitung seluruh pohon; cut-off diterapkan setelahnya.
    Mengembalikan None jika dibatalkan.
    """
    n_facility = len(facility_vertices)
    demand_vertices = np.asarray(demand_vertices, dtype=np.int64)
    attached = demand_vertices >= 0

    matrix = np.full((n_facility, len(demand_vertices)), np.inf,
                     dtype=np.float64)

    for i, start_vertex in enumerate(facility_vertices):
        if _is_canceled(feedback):
            return None
        if start_vertex >= 0:
            _, costs = QgsGraphAnalyzer.dijkstra(graph, start_vertex, 0)
            costs = np.asarray(costs, dtype=np.float64)
            matrix[i, attached] = costs[demand_vertices[attached]]
        _set_progress(feedback, start + span * (i + 1) / n_facility)

    matrix[matrix > cutoff] = np.inf
    return matrix


# ----------------------------------------------------------------------
# Matriks biaya
# ----------------------------------------------------------------------
def build_matrix(road_layer, crs, facility_points, demand_points, cutoff,
                 is_travel_time=False, direction_field="",
                 forward_value="", backward_value="", both_value="",
                 speed_field="", default_speed=30.0, feedback=None):
    """Matriks biaya fasilitas -> demand dan demand -> fasilitas.

    Arah tidak didefinisikan: satu graf dua arah, kedua matriks sama.
    Arah didefinisikan: dua graf (searah dan terbalik), kedua matriks
    dapat berbeda.
    Satuan biaya dan cutoff: meter, atau menit jika is_travel_time True.
    Mengembalikan None jika dibatalkan.
    """
    _set_progress(feedback, 15)

    facility_points = list(facility_points)
    demand_points = list(demand_points)
    n_facility = len(facility_points)

    if not n_facility or not demand_points:
        raise InputError("Facility and demand points must not be empty.")
    if not math.isfinite(cutoff) or cutoff <= 0:
        raise InputError("The cut-off must be greater than 0.")
    if is_travel_time and _valid_speed(default_speed) is None:
        raise InputError("The default speed must be greater than 0.")

    direction = _direction_settings(
        road_layer, direction_field,
        forward_value, backward_value, both_value)
    directed = direction[0] >= 0

    speed_index = -1
    if is_travel_time and speed_field:
        speed_index = _field_index(road_layer, speed_field, "Speed")

    warnings = _check_road_attributes(
        road_layer, direction, speed_index, feedback)
    if _is_canceled(feedback):
        return None

    prepared_network = _prepare_network(
        road_layer, crs, direction, is_travel_time,
        speed_index, default_speed, feedback)
    if prepared_network is None:
        return None
    network_layer, network_direction, make_strategy = prepared_network

    all_points = facility_points + demand_points
    reverse_flags = (False, True) if directed else (False,)
    span = 65.0 / len(reverse_flags)  # rentang progress 15-80 per graf
    build_span = span * 0.4

    matrices = []
    for k, reverse in enumerate(reverse_flags):
        start = 15 + k * span

        built = _build_graph(
            network_layer, crs, all_points, network_direction,
            make_strategy(), reverse, feedback, start, build_span)
        if built is None:
            return None
        graph, tied_points = built

        vertices = [graph.findVertex(point) for point in tied_points]
        if k == 0:  # peringatan titik cukup dilaporkan sekali
            warnings += _point_warnings(
                facility_points, demand_points, tied_points, vertices)

        matrix = _dijkstra_matrix(
            graph, vertices[:n_facility], vertices[n_facility:], cutoff,
            feedback, start + build_span, span - build_span)
        if matrix is None:
            return None
        matrices.append(matrix)

    cost_fd = matrices[0]
    cost_df = matrices[1] if directed else cost_fd

    unit = "min" if is_travel_time else "m"
    unmatched_facility = int(np.count_nonzero(
        ~np.isfinite(cost_fd).any(axis=1)))
    unmatched_demand = int(np.count_nonzero(
        ~np.isfinite(cost_df).any(axis=0)))
    if unmatched_facility:
        warnings.append(
            f"{unmatched_facility} facility point(s) have no connected demand "
            f"point within the cut-off ({cutoff:g} {unit})."
        )
    if unmatched_demand:
        warnings.append(
            f"{unmatched_demand} demand point(s) have no connected facility "
            f"point within the cut-off ({cutoff:g} {unit})."
        )

    _set_progress(feedback, 80)
    return CostMatrixResult(cost_fd, cost_df, directed, warnings)