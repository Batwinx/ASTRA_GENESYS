from dataclasses import dataclass
import numpy as np
from .soma import SomaController


@dataclass(slots=True)
class AstrocyteTelemetry:
    """Eingangs-Datenpaket aus einem beliebigen Astrozyten- oder SNN-System."""
    ca_gain: float = 0.5           # 0.0 - 1.0: Salienz / Neuheits-Druck
    ca_homeostasis: float = 0.5    # 0.0 (zu still) bis 1.0 (übererregt), 0.5 = Balance
    ca_consolidation: float = 0.5  # 0.0 - 1.0: Stabilität des aktuellen Wissens
    dead_neuron_ratio: float = 0.0 # 0.0 - 1.0: Anteil ausgefallener/stiller Neuronen
    cpu_load: float = 0.1          # 0.0 - 1.0: Aktuelle Systemlast


@dataclass(slots=True)
class GenesisDirective:
    """Ausgangs-Befehle von ASTRA_GENESYS an das Zielnetzwerk."""
    spawn_excitatory: int = 0      # Anzahl neu zu erzeugender erregender Neuronen
    spawn_inhibitory: int = 0      # Anzahl neu zu erzeugender dämpfender Neuronen
    prune_count: int = 0           # Anzahl abzubauender überflüssiger Neuronen
    global_plasticity: float = 0.1 # Empfohlene Lernrate für das Zielnetz


class NicheBridge:
    """Entkoppelte Brücke zwischen Astrozyten-Telemetrie und SomaController."""

    def __init__(self, target_neurons: int = 64, pool_capacity: int = 1024):
        self.soma = SomaController(target_neurons=target_neurons, pool_capacity=pool_capacity)
        self._last_mature_count = 0

    def sync(
        self,
        telemetry: AstrocyteTelemetry,
        activity_scores: np.ndarray | None = None,
    ) -> GenesisDirective:
        """Verarbeitet einen Astrozyten-Tick und liefert konkrete Struktur-Direktiven."""
        # Stress entsteht durch tote Neuronen, mangelnde Konsolidierung oder hohen Salienz-Druck
        stress = min(
            1.0,
            telemetry.dead_neuron_ratio * 1.5
            + (1.0 - telemetry.ca_consolidation) * 0.4
            + max(0.0, telemetry.ca_gain - 0.7) * 0.5,
        )

        before_mature = int(np.sum(self.soma.pool.phase == 8))

        stats = self.soma.step(
            error_rate=stress,
            excitation_level=telemetry.ca_homeostasis,
            cpu_load=telemetry.cpu_load,
            activity_scores=activity_scores,
        )

        after_mature = stats["mature"]
        delta = after_mature - before_mature

        spawn_exc = 0
        spawn_inh = 0
        prune = 0

        if delta > 0:
            # Entscheide anhand der Polarität, ob erregende oder dämpfende Knoten entstehen
            if self.soma.signal.gaba_glutamate_bias >= 0.0:
                spawn_exc = delta
            else:
                spawn_inh = delta
        elif delta < 0:
            prune = abs(delta)

        # Durchschnittliche Plastizität aller aktiven Zellen als Meta-Parameter
        active_mask = (self.soma.pool.phase == 7) | (self.soma.pool.phase == 8)
        avg_plast = float(np.mean(self.soma.pool.plasticity[active_mask])) if np.any(active_mask) else 0.05

        return GenesisDirective(
            spawn_excitatory=spawn_exc,
            spawn_inhibitory=spawn_inh,
            prune_count=prune,
            global_plasticity=round(avg_plast, 4),
        )
