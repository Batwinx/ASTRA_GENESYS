import numpy as np
from genesys.affinity import pin_to_quietest_core
from genesys.soma import SomaController
from genesys.pool import PHASE_DEAD, PHASE_MATURE, PHASE_NEUROBLAST
from genesys.tissue import step_tissue_compute


def main():
    core = pin_to_quietest_core(background_mode=True)
    CAPACITY = 256
    INPUT_DIM = 8
    TARGET_NEURONS = 40

    soma = SomaController(target_neurons=TARGET_NEURONS, pool_capacity=CAPACITY)
    rng = np.random.default_rng(7)

    # Cache-residente Gewichtungs-Matrix (256 * 8 * 4 Bytes = 8 KB!)
    weights = rng.uniform(-0.2, 0.2, size=(CAPACITY, INPUT_DIM)).astype(np.float32)
    activity_scores = np.zeros(CAPACITY, dtype=np.float32)

    # Ein festes Ziel-Muster (das "Wissen", das das Gewebe lernen und bewahren soll)
    true_pattern = np.array([0.8, -0.5, 0.4, 0.9, -0.7, 0.2, -0.3, 0.6], dtype=np.float32)
    x_input = np.array([1.0, 0.5, -1.0, 0.8, -0.5, 1.0, -0.8, 0.6], dtype=np.float32)
    target_out = float(np.tanh(np.dot(true_pattern, x_input) * 0.35))

    print(f"=== ASTRA_GENESYS SELF-HEALING LERN-DEMO (Auto-Core Phys #{core['physical_core']}) ===")
    print(f"Ziel-Output des Signals: {target_out:+.4f}\n")

    error_window = []

    for tick in range(1, 301):
        # Merken, welche Slots vor dem Schritt tot waren (für frische Synapsen bei Neugeburt)
        was_dead = (soma.pool.phase == PHASE_DEAD)

        # 1. Gewebe rechnet und lernt gemäß Plastizitäts-Stufe
        pred, abs_err = step_tissue_compute(
            soma.pool.phase,
            soma.pool.plasticity,
            soma.pool.polarity,
            weights,
            x_input,
            target_out,
            activity_scores,
        )
        error_window.append(abs_err)
        if len(error_window) > 10:
            error_window.pop(0)
        avg_err = float(np.mean(error_window))

        # 2. Soma regelt Nischensignale, Pruning & Zellzyklus
        stats = soma.step(
            error_rate=avg_err,
            excitation_level=0.35,  # Leicht exzitatorisches Umfeld (+bias)
            cpu_load=0.15,
            activity_scores=activity_scores,
        )

        # Neu geborene Zellen bekommen frische, unvoreingenommene Synapsen
        newly_born = was_dead & (soma.pool.phase != PHASE_DEAD)
        if np.any(newly_born):
            n_born = int(np.sum(newly_born))
            weights[newly_born] = rng.uniform(-0.15, 0.15, size=(n_born, INPUT_DIM)).astype(np.float32)

        # 3. Katastrophe in Tick 150: 60 % der reifen Neuronen sterben + Teil-Gedächtnisverlust!
        if tick == 150:
            mature_idx = np.flatnonzero(soma.pool.phase == PHASE_MATURE)
            victims = mature_idx[: int(len(mature_idx) * 0.6)]
            for idx in victims:
                soma.pool.phase[idx] = PHASE_DEAD
                soma.pool.free_top += 1
                soma.pool.free_stack[soma.pool.free_top] = idx
            # Die überlebenden Zellen werden zusätzlich durch Rauschen gestört
            survivors = np.flatnonzero(soma.pool.phase == PHASE_MATURE)
            weights[survivors] += rng.normal(0, 0.35, size=(len(survivors), INPUT_DIM)).astype(np.float32)
            print("\n>>> LÄSION IN TICK 150: 60 % der Neuronen zerstört & Rest gestört! <<<\n")

        if tick % 25 == 0:
            print(
                f"Tick {tick:03d} | Reife: {stats['mature']:2d}/40 | Neuroblasten: {stats['neuroblasts']:2d} | "
                f"Wnt: {stats['wnt']:.2f} | Output: {pred:+.4f} (Soll: {target_out:+.4f}) | Fehler: {avg_err:.4f}"
            )


if __name__ == "__main__":
    main()
