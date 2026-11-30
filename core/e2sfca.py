"""
e2sfca.py
---------
Enhanced Two-Step Floating Catchment Area (E2SFCA) calculation
"""

DECAY_GAUSSIAN = "Gaussian Function"
DECAY_QUADRATIC = "Quadratic Function"
DECAY_EXPONENTIAL = "Exponential Function"
DECAY_FUNCTIONS = (DECAY_GAUSSIAN, DECAY_QUADRATIC, DECAY_EXPONENTIAL)


#Awal disini
from dataclasses import dataclass

import numpy as np

# Pure NumPy (no QGIS dependency), so it can be checked independently.
# Symbols:
#     S     facility capacity
#     P     population of a demand point
#     POP_W weighted population,   sum_k P_k W(d_kj),  d_kj <= d0 (Step 1)
#     R_j   supply-to-demand ratio, S_j / POP_W_j  (0 if POP_W_j = 0)
#     N_DM  number of demand points within d0 of a facility
#     A_i   accessibility index,   sum_j R_j W(d_ij),  d_ij <= d0 (Step 2)
#     N_FC  number of facilities within d0 of a demand point

DECAY_GAUSSIAN = "Gaussian Function"
DECAY_QUADRATIC = "Quadratic Function"
DECAY_EXPONENTIAL = "Exponential Function"
DECAY_FUNCTIONS = (DECAY_GAUSSIAN, DECAY_QUADRATIC, DECAY_EXPONENTIAL)
# Extra functions from the .pyt reference: usable with distance_weight() and
# compute_e2sfca() only; the plugin pipeline accepts DECAY_FUNCTIONS
DECAY_BINARY = "Binary Function"
DECAY_POWER = "Power Function"
DECAY_ZONES = "Zonal Function"

_METHOD_KEYS = {
    DECAY_GAUSSIAN: "GAUSSIAN", DECAY_QUADRATIC: "QUADRATIC",
    DECAY_EXPONENTIAL: "EXPONENTIAL", DECAY_BINARY: "BINARY",
    DECAY_POWER: "POWER", DECAY_ZONES: "ZONES",
}

CLASS_NATURAL_BREAKS = "NATURAL BREAKS"
CLASS_QUANTILE = "QUANTILE"
CLASS_EQUAL_INTERVAL = "EQUAL INTERVAL"
CLASS_MANUAL = "MANUAL"
CLASS_METHODS = (CLASS_QUANTILE, CLASS_EQUAL_INTERVAL, CLASS_NATURAL_BREAKS,
                 CLASS_MANUAL)


@dataclass
class AccessibilityResult:
    pop_w: np.ndarray    # per facility
    r: np.ndarray        # per facility
    n_dm: np.ndarray     # per facility
    a: np.ndarray        # per demand point; NaN when P <= 0
    n_fc: np.ndarray     # per demand point


# ======================================================================
# DISTANCE DECAY
# ======================================================================
def method_key(method):
    """Accept a dialog name or a short .pyt name (e.g. 'GAUSSIAN')."""
    if method in _METHOD_KEYS:
        return _METHOD_KEYS[method]
    key = str(method).strip().upper()
    if key in _METHOD_KEYS.values():
        return key
    raise ValueError(f"Unknown decay function: {method}")


def parse_number_list(text):
    """'2;5;10' -> [2.0, 5.0, 10.0]. Use ';' (or ',') as separator and '.'
    as the decimal mark."""
    if text is None or str(text).strip() == "":
        raise ValueError("Enter numbers separated by semicolons, e.g. 2;5;10.")
    try:
        values = [float(x) for x in str(text).replace(",", ";").split(";")
                  if x.strip()]
    except ValueError:
        raise ValueError("Invalid format: use numbers separated by "
                         "semicolons, e.g. 2;5;10.")
    if not values or not all(np.isfinite(values)):
        raise ValueError("The list must contain finite numbers.")
    return values


def parse_zone_breaks(text):
    """Upper limit of each zone; the last one is d0."""
    values = parse_number_list(text)
    if len(values) < 2:
        raise ValueError("At least 2 zones (2 upper limits) are required.")
    if values[0] <= 0:
        raise ValueError("Zone limits must be greater than 0.")
    if any(b <= a for a, b in zip(values, values[1:])):
        raise ValueError("Zone limits must be increasing (enter distances or "
                         "times, not weights).")
    return values


def _gaussian(d, d0):
    """Normalized Gaussian: W(0) = 1, W(d0) = 0."""
    d = np.asarray(d, dtype=float)
    return ((np.exp(-0.5 * (d / d0) ** 2) - np.exp(-0.5))
            / (1.0 - np.exp(-0.5)))


def zone_weights_from_breaks(breaks):
    """Weight per zone = normalized Gaussian at the zone midpoint."""
    upper = np.asarray(breaks, dtype=float)
    lower = np.concatenate(([0.0], upper[:-1]))
    return _gaussian((lower + upper) / 2.0, upper[-1])


def distance_weight(d, d0, method=DECAY_GAUSSIAN, beta=1.0, zone_breaks=None):
    """
    Distance decay W(d); 0 for d > d0.

    GAUSSIAN    : (exp(-0.5 (d/d0)^2) - exp(-0.5)) / (1 - exp(-0.5))
    QUADRATIC   : 1 - (d/d0)^2          (Epanechnikov form; not in the .pyt)
    EXPONENTIAL : exp(-beta * d / d0)
    BINARY      : 1                      (standard 2SFCA)
    POWER       : (max(d, 0.05 d0) / (0.05 d0)) ^ -beta
    ZONES       : constant Gaussian weight per zone; last limit = d0
    """
    if d0 is None or d0 <= 0:
        raise ValueError("d0 must be greater than 0.")
    key = method_key(method)
    d = np.asarray(d, dtype=float)

    if key == "GAUSSIAN":
        weight = _gaussian(d, d0)
    elif key == "QUADRATIC":
        weight = 1.0 - (d / d0) ** 2
    elif key == "EXPONENTIAL":
        weight = np.exp(-float(beta) * d / d0)
    elif key == "BINARY":
        weight = np.ones_like(d)
    elif key == "POWER":
        floor = 0.05 * d0
        weight = (np.maximum(d, floor) / floor) ** (-float(beta))
    else:  # ZONES
        if zone_breaks is None:
            raise ValueError("The zonal function needs zone limits.")
        upper = np.asarray(zone_breaks, dtype=float)
        if abs(upper[-1] - d0) > 1e-9 * max(1.0, d0):
            raise ValueError(f"The last zone limit ({upper[-1]:g}) must equal "
                             f"d0 ({d0:g}).")
        zone_weights = zone_weights_from_breaks(upper)
        # a distance exactly on a limit belongs to the farther zone
        index = np.clip(np.searchsorted(upper, d, side="right"),
                        0, len(upper) - 1)
        weight = zone_weights[index]

    return np.where(d <= d0, weight, 0.0)


# ======================================================================
# E2SFCA
# ======================================================================
def compute_e2sfca(facility_index, demand_index, distance, supply, population,
                   d0_step1, d0_step2=None, method=DECAY_GAUSSIAN, beta=1.0,
                   zone_breaks=None):
    """
    facility_index, demand_index, distance : one entry per OD pair
        (each facility-demand pair appears once)
    supply     : S per facility
    population : P per demand point
    """
    if d0_step2 is None:
        d0_step2 = d0_step1
    facility_index = np.asarray(facility_index, dtype=np.int64)
    demand_index = np.asarray(demand_index, dtype=np.int64)
    distance = np.asarray(distance, dtype=float)
    supply = np.asarray(supply, dtype=float)
    population = np.asarray(population, dtype=float)
    supply = np.where(np.isfinite(supply), supply, 1.0)
    population = np.where(np.isfinite(population), population, 0.0)
    n_fac, n_dem = supply.size, population.size

    # Step 1: R_j = S_j / sum_k P_k W(d_kj)
    w1 = distance_weight(distance, d0_step1, method, beta, zone_breaks)
    pop_w = np.bincount(facility_index, weights=population[demand_index] * w1,
                        minlength=n_fac)
    n_dm = np.bincount(facility_index[distance <= d0_step1], minlength=n_fac)
    r = np.divide(supply, pop_w, out=np.zeros(n_fac), where=pop_w > 0)

    # Step 2: A_i = sum_j R_j W(d_ij)
    w2 = distance_weight(distance, d0_step2, method, beta, zone_breaks)
    a = np.bincount(demand_index, weights=r[facility_index] * w2,
                    minlength=n_dem).astype(float)
    n_fc = np.bincount(demand_index[distance <= d0_step2], minlength=n_dem)
    a[population <= 0] = np.nan

    return AccessibilityResult(pop_w.astype(float), r,
                               n_dm.astype(int), a, n_fc.astype(int))


def scale_accessibility(a, scale):
    """A_SCL = A * scale."""
    if scale is None or scale <= 0:
        raise ValueError("The scale factor must be greater than 0.")
    return np.asarray(a, dtype=float) * float(scale)


# ======================================================================
# CLASSIFICATION & UNDERSERVED
# ======================================================================
def _valid(values):
    values = np.asarray(values, dtype=float)
    return values[np.isfinite(values)]


def jenks_edges(values, k, max_n=3000):
    """Natural Breaks (Fisher-Jenks): upper limits of classes 1..k-1 that
    minimize the within-class sum of squared deviations."""
    v = np.sort(_valid(values))
    if v.size == 0:
        return np.array([])
    k = min(int(k), np.unique(v).size)
    if len(v) > max_n:
        v = np.quantile(v, np.linspace(0.0, 1.0, max_n))
        k = min(k, np.unique(v).size)
    if k < 2:
        return np.array([])
    n = len(v)
    c1 = np.concatenate(([0.0], np.cumsum(v)))
    c2 = np.concatenate(([0.0], np.cumsum(v * v)))
    idx = np.arange(n)
    cost_table = np.full((k, n), np.inf)
    back = np.zeros((k, n), dtype=int)
    cost_table[0] = (c2[1:] - c2[0]) - (c1[1:] - c1[0]) ** 2 / (idx + 1)
    for m in range(1, k):
        for i in range(m, n):
            j = np.arange(m, i + 1)          # start of class m+1
            s1 = c1[i + 1] - c1[j]
            cost = (cost_table[m - 1][j - 1] + (c2[i + 1] - c2[j])
                    - s1 * s1 / (i - j + 1))
            best = int(np.argmin(cost))
            cost_table[m][i] = cost[best]
            back[m][i] = j[best]
    edges, end = [], n - 1
    for m in range(k - 1, 0, -1):
        start = int(back[m][end])
        edges.append(v[start - 1])
        end = start - 1
    return np.unique(edges)


def class_edges(values, method=CLASS_NATURAL_BREAKS, n_classes=5,
                manual_breaks=None):
    method = str(method or CLASS_NATURAL_BREAKS).strip().upper()
    if method not in CLASS_METHODS:
        raise ValueError(f"Unknown classification method: {method}")
    if method == CLASS_MANUAL:
        return np.array(sorted(parse_number_list(manual_breaks)))
    if n_classes is None or int(n_classes) < 2:
        raise ValueError("At least 2 classes are required.")
    v = _valid(values)
    if v.size == 0:
        raise ValueError("There is no accessibility value to classify.")
    n_classes = int(n_classes)
    if method == CLASS_QUANTILE:
        return np.unique(np.quantile(v, np.linspace(0, 1, n_classes + 1)[1:-1]))
    if method == CLASS_EQUAL_INTERVAL:
        return np.unique(np.linspace(v.min(), v.max(), n_classes + 1)[1:-1])
    return jenks_edges(v, n_classes)


def classify(values, edges):
    """Class numbers starting at 1; 0 = not classified. A value equal to a
    limit belongs to the lower class."""
    values = np.asarray(values, dtype=float)
    classes = np.digitize(values, np.asarray(edges, dtype=float),
                          right=True) + 1
    return np.where(np.isfinite(values), classes, 0).astype(int)


def flag_underserved(values, threshold):
    """1 = underserved (value <= threshold), 0 = not, -1 = not assessed."""
    values = np.asarray(values, dtype=float)
    flags = np.where(values <= threshold, 1, 0)
    return np.where(np.isfinite(values), flags, -1).astype(int)


def underserved_summary(flags, population):
    flags = np.asarray(flags)
    population = np.asarray(population, dtype=float)
    assessed = float(population[flags >= 0].sum())
    under = float(population[flags == 1].sum())
    return {
        "areas": int((flags == 1).sum()),
        "population": under,
        "assessed_population": assessed,
        "percent": 100.0 * under / assessed if assessed else 0.0,
    }