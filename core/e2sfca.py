# -*- coding: utf-8 -*-
"""Perhitungan E2SFCA dan fungsi peluruhan jarak (NumPy)."""

from dataclasses import dataclass, field

import numpy as np

from .utils import InputError

DECAY_GAUSSIAN = "Gaussian Function"
DECAY_QUADRATIC = "Quadratic Function"
DECAY_EXPONENTIAL = "Exponential Function"

_DECAY_FUNCTIONS = (DECAY_GAUSSIAN, DECAY_QUADRATIC, DECAY_EXPONENTIAL)


@dataclass
class E2SFCAResult:
    scores: np.ndarray            # A_i asli, (n_demand,)
    reachable_counts: np.ndarray  # jumlah fasilitas dengan W > 0
    warnings: list = field(default_factory=list)


# ----------------------------------------------------------------------
# Helper
# ----------------------------------------------------------------------
def _is_canceled(feedback):
    return feedback is not None and feedback.isCanceled()


def _set_progress(feedback, value):
    if feedback is not None:
        feedback.setProgress(value)


def _validate_vector(values, size, label):
    """Array 1D berukuran sesuai, berhingga, dan tidak negatif."""
    array = np.asarray(values, dtype=np.float64)
    if array.shape != (size,):
        raise InputError(
            f"{label} must be a one-dimensional array with {size} values."
        )
    if not np.all(np.isfinite(array)) or np.any(array < 0):
        raise InputError(f"{label} must contain finite values >= 0.")
    return array


# ----------------------------------------------------------------------
# Bobot peluruhan jarak
# ----------------------------------------------------------------------
def compute_weights(cost_matrix, cutoff, decay_function, beta=3.0):
    """W(d); bernilai 0.0 jika d > cutoff atau d tak berhingga."""
    cost = np.asarray(cost_matrix, dtype=np.float64)

    if not np.isfinite(cutoff) or cutoff <= 0:
        raise InputError("The cut-off must be greater than 0.")
    if decay_function not in _DECAY_FUNCTIONS:
        raise InputError(f"Unsupported decay function: {decay_function}")
    if decay_function == DECAY_EXPONENTIAL and (
            not np.isfinite(beta) or beta <= 0):
        raise InputError("The exponential beta must be greater than 0.")
    if np.any(np.isnan(cost)) or np.any(cost < 0):
        raise InputError("The cost matrix must not contain NaN or negative values.")

    weights = np.zeros_like(cost)
    within = np.isfinite(cost) & (cost <= cutoff)
    ratio = cost[within] / cutoff

    if decay_function == DECAY_GAUSSIAN:
        edge = np.exp(-0.5)
        values = (np.exp(-0.5 * ratio ** 2) - edge) / (1.0 - edge)
    elif decay_function == DECAY_QUADRATIC:
        values = 1.0 - ratio ** 2
    else:
        values = np.exp(-beta * ratio)

    weights[within] = values
    return weights


# ----------------------------------------------------------------------
# E2SFCA
# ----------------------------------------------------------------------
def calculate(cost_fd, cost_df, capacities, populations, cutoff,
              decay_function, beta=3.0, feedback=None):
    """Hitung indeks aksesibilitas E2SFCA.

    cost_fd: biaya fasilitas -> demand, (n_facility, n_demand), untuk Step 1.
    cost_df: biaya demand -> fasilitas, ukuran sama, untuk Step 2.
    Jika arah tidak didefinisikan, cost_df adalah objek yang sama dengan
    cost_fd.
    Mengembalikan None jika dibatalkan.
    """
    if _is_canceled(feedback):
        return None
    _set_progress(feedback, 80)

    same_matrix = cost_df is cost_fd
    cost_fd = np.asarray(cost_fd, dtype=np.float64)
    if cost_fd.ndim != 2 or 0 in cost_fd.shape:
        raise InputError("The cost matrix must be a non-empty 2D array.")
    n_facility, n_demand = cost_fd.shape

    if not same_matrix:
        cost_df = np.asarray(cost_df, dtype=np.float64)
        if cost_df.shape != cost_fd.shape:
            raise InputError("The two cost matrices must have the same shape.")

    capacities = _validate_vector(capacities, n_facility, "Capacities")
    populations = _validate_vector(populations, n_demand, "Populations")

    weights_fd = compute_weights(cost_fd, cutoff, decay_function, beta)
    weights_df = (weights_fd if same_matrix
                  else compute_weights(cost_df, cutoff, decay_function, beta))
    reachable_counts = np.count_nonzero(weights_df > 0, axis=0)
    if _is_canceled(feedback):
        return None
    _set_progress(feedback, 83)

    # Step 1: rasio kapasitas terhadap populasi terbobot (fasilitas -> demand)
    weighted_population = weights_fd @ populations
    served = weighted_population > 0
    ratios = np.divide(
        capacities,
        weighted_population,
        out=np.zeros(n_facility, dtype=np.float64),
        where=served,
    )
    if _is_canceled(feedback):
        return None
    _set_progress(feedback, 86)

    # Step 2: jumlah rasio terbobot tiap titik demand (demand -> fasilitas)
    scores = weights_df.T @ ratios

    if not np.all(np.isfinite(scores)):
        raise InputError(
            "The calculation produced non-finite scores. "
            "Check the capacity and population values."
        )

    warnings = []
    unserved_facilities = int(np.count_nonzero(~served))
    if unserved_facilities:
        warnings.append(
            f"{unserved_facilities} facility point(s) have a weighted "
            "population of 0; their capacity ratio was set to 0."
        )

    if _is_canceled(feedback):
        return None
    _set_progress(feedback, 90)
    return E2SFCAResult(scores, reachable_counts, warnings)