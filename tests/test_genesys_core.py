import tracemalloc
import numpy as np
from genesys.soma import SomaController
from genesys.pool import (
    StemCellPool, PHASE_DEAD, PHASE_G0_QNSC, PHASE_MATURE
)
from genesys.cycle import step_stem_cells
from genesys.tissue import step_tissue_compute


def test_checkpoint_aborts_on_low_budget():
    """G1/S-Checkpoint muss Zellen bei Energiemangel zurück in G0 schicken."""
    pool = StemCellPool(capacity=32)
    pool.seed_quiescent_cells(5)

    for _ in range(15):
        pool.free_top = step_stem_cells(
            pool.phase, pool.generation, pool.progress, pool.fitness,
            pool.plasticity, pool.polarity, pool.age, pool.free_stack,
            pool.free_top, notch=0.1, wnt=0.9, bias=0.0, budget=0.35
        )

    assert np.sum(pool.phase == PHASE_G0_QNSC) == 5
    assert np.sum(pool.phase == PHASE_MATURE) == 0


def test_self_healing_and_apoptosis_recycling():
    """System heilt Verluste bis zum Zielwert und recycelt tote Slots fehlerfrei."""
    TARGET = 20
    MAX_OVERSHOOT = 4

    soma = SomaController(target_neurons=TARGET, pool_capacity=128)

    for _ in range(150):
        stats = soma.step(error_rate=0.0, excitation_level=0.5, cpu_load=0.1)
    assert TARGET <= stats["mature"] <= TARGET + MAX_OVERSHOOT

    mature_idx = np.flatnonzero(soma.pool.phase == PHASE_MATURE)[:10]
    for idx in mature_idx:
        soma.pool.phase[idx] = PHASE_DEAD
        soma.pool.free_top += 1
        soma.pool.free_stack[soma.pool.free_top] = idx

    for _ in range(150):
        stats = soma.step(error_rate=0.0, excitation_level=0.5, cpu_load=0.1)

    assert TARGET <= stats["mature"] <= TARGET + MAX_OVERSHOOT

    active_cells = int(np.sum(soma.pool.phase != PHASE_DEAD))
    free_slots = soma.pool.free_top + 1
    assert active_cells + free_slots == 128


def test_zero_allocation_in_hot_loop():
    """Garantiert, dass der Simulationstakt im L1-Cache keinen zusätzlichen RAM belegt."""
    soma = SomaController(target_neurons=50, pool_capacity=512)
    soma.step()

    tracemalloc.start()
    mem_before, _ = tracemalloc.get_traced_memory()

    for _ in range(5000):
        soma.step(error_rate=0.2, excitation_level=0.5, cpu_load=0.2)

    mem_after, _ = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    assert (mem_after - mem_before) < 2048


def test_functional_recovery_after_lesion():
    """Prüft, dass das Gewebe nach Zelltod nicht nur Zellen ersetzt, sondern den Fehler wieder senkt."""
    soma = SomaController(target_neurons=30, pool_capacity=128)
    rng = np.random.default_rng(123)
    weights = rng.uniform(-0.2, 0.2, size=(128, 4)).astype(np.float32)
    scores = np.zeros(128, dtype=np.float32)
    x = np.array([1.0, -0.5, 0.8, 0.3], dtype=np.float32)
    target = 0.65

    # 1. Lernphase
    for _ in range(220):
        _, err = step_tissue_compute(
            soma.pool.phase, soma.pool.plasticity, soma.pool.polarity,
            weights, x, target, scores
        )
        soma.step(error_rate=err, excitation_level=0.3, cpu_load=0.1, activity_scores=scores)

    assert err < 0.10  # Signal wurde erfolgreich gelernt

    # 2. 70 % der reifen Neuronen zerstören & Rest stören
    mature = np.flatnonzero(soma.pool.phase == PHASE_MATURE)
    for idx in mature[: int(len(mature) * 0.7)]:
        soma.pool.phase[idx] = PHASE_DEAD
        soma.pool.free_top += 1
        soma.pool.free_stack[soma.pool.free_top] = idx
    weights[:] += rng.normal(0, 0.5, size=weights.shape).astype(np.float32)

    # 3. Heilungs- und Umlernphase
    for _ in range(250):
        _, err_after = step_tissue_compute(
            soma.pool.phase, soma.pool.plasticity, soma.pool.polarity,
            weights, x, target, scores
        )
        soma.step(error_rate=err_after, excitation_level=0.3, cpu_load=0.1, activity_scores=scores)

    assert err_after < 0.10  # Fehler wurde durch neue Neuroblasten wieder geheilt
