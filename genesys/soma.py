import numpy as np
from genesys.niche import NicheSignal
from genesys.pool import (
    StemCellPool, PHASE_DEAD, PHASE_G0_QNSC,
    PHASE_NEUROBLAST, PHASE_MATURE
)
from .cycle import step_stem_cells


class SomaController:
    """Geschlossener Self-Healing- und Selbstoptimierungs-Regelkreis."""

    def __init__(self, target_neurons: int = 64, pool_capacity: int = 1024):
        self.target_neurons = target_neurons
        self.pool = StemCellPool(capacity=pool_capacity)
        self.signal = NicheSignal()

        # Start-Pool: 10 % der Zielgröße als ruhende Stammzellen (qNSC)
        initial_stem_cells = max(4, target_neurons // 10)
        self.pool.seed_quiescent_cells(initial_stem_cells)

    def observe_and_regulate(
        self,
        error_rate: float,
        excitation_level: float,
        cpu_load: float,
    ) -> NicheSignal:
        """Übersetzt System-Metriken in Nischensignale (inkl. Pipeline-Hemmung)."""
        # Zählt fertige Neuronen + Neuroblasten/IPCs + Stammzellen ab der S-Phase (3..8)
        in_pipeline = int(np.sum((self.pool.phase >= 3) & (self.pool.phase <= 8)))
        missing = max(0, self.target_neurons - in_pipeline)
        deficit = missing / max(1, self.target_neurons)

        # 1. Aktivierung vs. Ruhe (Homöostase)
        # Fehlen >= 4 Zellen: wnt > 0.6 (schnelle Transit-Amplifikation aktiv)
        # Fehlen 1..3 Zellen: wnt = 0.55 (sanfte 1-zu-1-Teilung ohne Überschwingen)
        if missing >= 4:
            demand = min(1.0, 0.65 + deficit * 0.35 + error_rate * 0.4)
        elif missing > 0:
            demand = 0.55
        else:
            demand = min(1.0, error_rate * 0.8)

        self.signal.wnt_activation = demand
        self.signal.notch_quiescence = 1.0 - demand

        # 2. Polarität: Zu viel Erregung (> 0.5) -> inhibitorische Zellen (-bias)
        self.signal.gaba_glutamate_bias = float(np.clip(0.5 - excitation_level, -1.0, 1.0))

        # 3. Metabolisches Budget aus verfügbarer CPU-Kapazität
        self.signal.metabolic_budget = float(np.clip(1.0 - cpu_load, 0.0, 1.0))

        return self.signal


    def update_fitness_and_prune(self, activity_scores: np.ndarray) -> None:
        """Selbstoptimierung: Bewertet Zellen anhand ihrer Aktivität (Pruning)."""
        active_mask = (self.pool.phase == PHASE_NEUROBLAST) | (self.pool.phase == PHASE_MATURE)
        # Exponentieller gleitender Durchschnitt für die Fitness
        self.pool.fitness[active_mask] = (
            0.85 * self.pool.fitness[active_mask] + 0.15 * activity_scores[active_mask]
        )

        # Reife Neuronen, deren Nutzen nach der Schonfrist dauerhaft unter 0.25 fällt -> Apoptose
        useless_mature = (
            (self.pool.phase == PHASE_MATURE)
            & (self.pool.age > 40)
            & (self.pool.fitness < 0.25)
        )
        for idx in np.flatnonzero(useless_mature):
            self.pool.phase[idx] = PHASE_DEAD
            self.pool.free_top += 1
            self.pool.free_stack[self.pool.free_top] = idx


    def step(
        self,
        error_rate: float = 0.0,
        excitation_level: float = 0.5,
        cpu_load: float = 0.2,
        activity_scores: np.ndarray | None = None,
    ) -> dict:
        """Führt einen vollständigen Regelungs- und Regenerations-Tick aus."""
        self.observe_and_regulate(error_rate, excitation_level, cpu_load)

        if activity_scores is not None:
            self.update_fitness_and_prune(activity_scores)

        self.pool.free_top = step_stem_cells(
            self.pool.phase,
            self.pool.generation,
            self.pool.progress,
            self.pool.fitness,
            self.pool.plasticity,
            self.pool.polarity,
            self.pool.age,
            self.pool.free_stack,
            self.pool.free_top,
            self.signal.notch_quiescence,
            self.signal.wnt_activation,
            self.signal.gaba_glutamate_bias,
            self.signal.metabolic_budget,
        )

        return {
            "qnsc": int(np.sum(self.pool.phase == PHASE_G0_QNSC)),
            "neuroblasts": int(np.sum(self.pool.phase == PHASE_NEUROBLAST)),
            "mature": int(np.sum(self.pool.phase == PHASE_MATURE)),
            "wnt": round(self.signal.wnt_activation, 2),
            "free_slots": int(self.pool.free_top + 1),
        }
