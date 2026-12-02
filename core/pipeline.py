# -*- coding: utf-8 -*-
"""Orkestrasi alur analisis E2SFCA."""

from dataclasses import dataclass

from .cost_matrix import build_matrix
from .e2sfca import calculate
from .utils import POINT_ON_SURFACE, prepare_inputs, write_output


@dataclass
class E2SFCAParams:
    facility_layer: object
    capacity_field: str
    population_layer: object
    population_field: str
    road_layer: object
    is_travel_time: bool
    direction_field: str
    forward_value: str
    backward_value: str
    both_value: str
    speed_field: str
    default_speed: float
    decay_function: str
    beta: float
    cutoff: float
    point_method: str = POINT_ON_SURFACE
    output_path: str = ""


def run_e2sfca(params, feedback=None):
    """Jalankan analisis E2SFCA. Mengembalikan None jika dibatalkan."""
    # Tahap 1: validasi dan penyiapan data
    prepared = prepare_inputs(
        params.facility_layer,
        params.capacity_field,
        params.population_layer,
        params.population_field,
        params.road_layer,
        point_method=params.point_method,
        feedback=feedback,
    )
    if prepared is None:
        return None

    # Tahap 2: matriks biaya
    matrix_res = build_matrix(
        params.road_layer,
        prepared.crs,
        prepared.facilities.points,
        prepared.demand.points,
        params.cutoff,
        is_travel_time=params.is_travel_time,
        direction_field=params.direction_field,
        forward_value=params.forward_value,
        backward_value=params.backward_value,
        both_value=params.both_value,
        speed_field=params.speed_field,
        default_speed=params.default_speed,
        feedback=feedback,
    )
    if matrix_res is None:
        return None

    # Tahap 3: perhitungan E2SFCA
    calc_res = calculate(
        matrix_res.cost_matrix,
        prepared.facilities.values,
        prepared.demand.values,
        params.cutoff,
        params.decay_function,
        beta=params.beta,
        feedback=feedback,
    )
    if calc_res is None:
        return None

    # Tahap 4: penulisan hasil
    warnings = [
        *prepared.warnings,
        *matrix_res.warnings,
        *calc_res.warnings,
    ]
    return write_output(
        params.population_layer,
        prepared.demand,
        calc_res.scores,
        calc_res.scaled_scores,
        calc_res.reachable_counts,
        output_path=params.output_path,
        protected_layers=(params.facility_layer, params.road_layer),
        warnings=warnings,
        feedback=feedback,
    )