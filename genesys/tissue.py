import numpy as np
from numba import njit
from .pool import PHASE_NEUROBLAST, PHASE_MATURE


@njit(fastmath=True)
def step_tissue_compute(
    phase: np.ndarray,
    plasticity: np.ndarray,
    polarity: np.ndarray,
    weights: np.ndarray,       # Form: (capacity, input_dim)
    x_input: np.ndarray,       # Form: (input_dim,)
    target_out: float,
    activity_scores: np.ndarray,
) -> tuple[float, float]:
    """
    Berechnet den Netzwerk-Output aller Neuroblasten und reifen Neuronen,
    passt Gewichtungen gemäß der Zell-Plastizität an und bewertet den Nutzen.
    Läuft komplett ohne Speicherallokation im Cache.
    """
    capacity, input_dim = weights.shape
    total_output = 0.0
    active_count = 0

    # 1. Vorwärtsdurchlauf (Forward Pass) aller funktionalen Zellen
    for i in range(capacity):
        p = phase[i]
        if p == PHASE_NEUROBLAST or p == PHASE_MATURE:
            acc = 0.0
            for j in range(input_dim):
                acc += weights[i, j] * x_input[j]
            # Polarität bestimmt, ob das Neuron exzitatorisch (+1) oder inhibitorisch (-1) wirkt
            sign = 1.0 if polarity[i] >= 0.0 else -1.0
            lr = 0.35 * plasticity[i]  # Neuroblasten lernen schnell, reife Neuronen bleiben stabil
            cell_out = np.tanh(acc) * sign
            total_output += cell_out
            active_count += 1

    if active_count == 0:
        return 0.0, 1.0

    prediction = total_output / active_count
    error = target_out - prediction
    abs_error = abs(error)

    # 2. Plastizitäts-Lernen & Fitness-Bewertung (für Selbstoptimierungs-Pruning)
    for i in range(capacity):
        p = phase[i]
        if p == PHASE_NEUROBLAST or p == PHASE_MATURE:
            sign = 1.0 if polarity[i] >= 0.0 else -1.0
            lr = 0.05 * plasticity[i]  # Neuroblasten (0.9) lernen 18x schneller als Reife (0.05)

            acc = 0.0
            for j in range(input_dim):
                acc += weights[i, j] * x_input[j]
                # Delta-Lernregel angepasst an Polarität
                weights[i, j] += lr * error * sign * x_input[j]

            cell_out = np.tanh(acc) * sign
            # Zellen, die in Richtung des Zielwerts arbeiten, erhalten hohe Fitness
            alignment = 1.0 - min(1.0, abs(target_out - cell_out))
            activity_scores[i] = alignment
        else:
            # Tote oder ruhende Zellen haben keine Aktivität
            activity_scores[i] = 0.0

    return prediction, abs_error
