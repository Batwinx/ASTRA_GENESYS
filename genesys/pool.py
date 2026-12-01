import numpy as np

# Zell-Phasen / Progenitor-Stufen als uint8-Konstanten
PHASE_DEAD = 0
PHASE_G0_QNSC = 1        # Ruhende Stammzelle (Standby)
PHASE_G1_ANSC = 2        # Aktivierte Stammzelle (Bedarfsprüfung)
PHASE_S_SYNTH = 3        # DNA/Blueprint-Kopie
PHASE_G2_CHECK = 4       # Qualitätsprüfung vor Teilung
PHASE_M_MITOSIS = 5      # Teilung in Progenitor
PHASE_IPC = 6            # Transit-Amplifying Progenitor (Schnellteilung)
PHASE_NEUROBLAST = 7     # Unreifes Neuron (Migration & hohe Plastizität)
PHASE_MATURE = 8         # Integriertes Neuron


class StemCellPool:
    """Cache-residenter Speicherpool ohne dynamische Allokation."""

    def __init__(self, capacity: int = 1024):
        self.capacity = capacity

        # Structure of Arrays (SoA) - zusammenhängend im Cache
        self.phase = np.zeros(capacity, dtype=np.uint8)
        self.generation = np.zeros(capacity, dtype=np.uint16)
        self.progress = np.zeros(capacity, dtype=np.float32)
        self.fitness = np.zeros(capacity, dtype=np.float32)
        self.plasticity = np.zeros(capacity, dtype=np.float32)
        self.polarity = np.zeros(capacity, dtype=np.float32)  # -1 (inhib.) bis +1 (exzit.)
        self.age = np.zeros(capacity, dtype=np.uint32)

        # Free-List für Apoptose (O(1) Allokation & Freigabe)
        self.free_stack = np.arange(capacity - 1, -1, -1, dtype=np.int32)
        self.free_top = capacity - 1

    def seed_quiescent_cells(self, count: int) -> None:
        """Initialisiert den Start-Pool an ruhenden Stammzellen (qNSC)."""
        for _ in range(min(count, self.free_top + 1)):
            idx = self.free_stack[self.free_top]
            self.free_top -= 1
            self.phase[idx] = PHASE_G0_QNSC
            self.generation[idx] += 1
            self.fitness[idx] = 1.0
            self.plasticity[idx] = 0.1
            self.age[idx] = 0
