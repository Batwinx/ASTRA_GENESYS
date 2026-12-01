import numpy as np
from numba import njit
from genesys.pool import (
    PHASE_DEAD, PHASE_G0_QNSC, PHASE_G1_ANSC, PHASE_S_SYNTH,
    PHASE_G2_CHECK, PHASE_M_MITOSIS, PHASE_IPC, PHASE_NEUROBLAST, PHASE_MATURE
)

@njit(fastmath=True)
def step_stem_cells(
    phase: np.ndarray,
    generation: np.ndarray,
    progress: np.ndarray,
    fitness: np.ndarray,
    plasticity: np.ndarray,
    polarity: np.ndarray,
    age: np.ndarray,
    free_stack: np.ndarray,
    free_top: int,
    notch: float,
    wnt: float,
    bias: float,
    budget: float,
) -> int:
    """Führt einen einzelnen Cache-lokalen Simulationstakt aus."""
    n = phase.shape[0]

    for i in range(n):
        p = phase[i]
        if p == PHASE_DEAD:
            continue

        age[i] += 1

        # 1. G0 (Ruhe) -> Aktivierung durch Wnt vs. Hemmung durch Notch
        if p == PHASE_G0_QNSC:
            if progress[i] < 0.0:
                progress[i] += 0.1  # Refraktärzeit abbauen
            elif wnt > notch and budget >= 0.4:
                phase[i] = PHASE_G1_ANSC
                progress[i] = 0.0

        # 2. G1/S-Checkpoint (Bedarfs- & Ressourcenprüfung)
        elif p == PHASE_G1_ANSC:
            if wnt <= notch:
                # Bedarf entfallen: zurück in die Ruhe
                phase[i] = PHASE_G0_QNSC
                progress[i] = 0.0
            else:
                progress[i] += 0.2 * wnt
                if progress[i] >= 1.0:
                    if budget >= 0.4 and wnt > 0.35:
                        phase[i] = PHASE_S_SYNTH
                        progress[i] = 0.0
                    else:
                        phase[i] = PHASE_G0_QNSC
                        progress[i] = 0.0

        # 3. S-Phase (Synthese / Parameter-Kopie)
        elif p == PHASE_S_SYNTH:
            progress[i] += 0.25
            if progress[i] >= 1.0:
                phase[i] = PHASE_G2_CHECK
                progress[i] = 0.0

        # 4. G2/M-Checkpoint (Integritätsprüfung vor Teilung)
        elif p == PHASE_G2_CHECK:
            if fitness[i] >= 0.8 and budget >= 0.3:
                phase[i] = PHASE_M_MITOSIS
            else:
                # Fehlerhafte Kopie -> Apoptose (Selbstzerstörung)
                phase[i] = PHASE_DEAD
                free_top += 1
                free_stack[free_top] = i

        # 5. Mitose (Asymmetrische Teilung: Mutter bleibt qNSC, Tochter wird IPC)
        elif p == PHASE_M_MITOSIS:
            if free_top >= 0:
                child = free_stack[free_top]
                free_top -= 1

                phase[child] = PHASE_IPC
                generation[child] += 1
                progress[child] = 0.0
                fitness[child] = 1.0
                plasticity[child] = 0.9  # Extrem hohe Lernrate für neue Aufgaben
                polarity[child] = bias   # Übernimmt lokalen GABA/Glutamat-Bedarf
                age[child] = 0

            # Mutterzelle kehrt in den geschützten G0-Ruhezustand zurück
            phase[i] = PHASE_G0_QNSC
            progress[i] = 0.0

        # 6. Progenitor -> Neuroblast (Differenzierung)
        elif p == PHASE_IPC:
            progress[i] += 0.3
            if progress[i] >= 1.0:
                phase[i] = PHASE_NEUROBLAST
                progress[i] = 0.0

        # 7. Neuroblast -> Integration oder Apoptose (Pruning)
        elif p == PHASE_NEUROBLAST:
            progress[i] += 0.15
            if fitness[i] < 0.4:
                phase[i] = PHASE_DEAD
                free_top += 1
                free_stack[free_top] = i
            elif progress[i] >= 1.0:
                phase[i] = PHASE_MATURE
                # Bleibt zunächst lernfähig und verfestigt sich danach schrittweise

        # 8. Reifes Neuron -> Kritische Jugendphase klingt langsam ab (Konsolidierung)
        elif p == PHASE_MATURE:
            if plasticity[i] > 0.05:
                plasticity[i] = max(0.05, plasticity[i] * 0.96)


    return free_top
