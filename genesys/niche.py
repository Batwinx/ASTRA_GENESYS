from dataclasses import dataclass

@dataclass(slots=True)
class NicheSignal:
    """Übersetzt Astrozyten-Calcium-Zustände in Stammzell-Signale."""
    notch_quiescence: float = 0.8   # 0.0 - 1.0: Hält Zellen in G0 (Ruhe)
    wnt_activation: float = 0.1     # 0.0 - 1.0: Weckt qNSC -> aNSC (Proliferation)
    gaba_glutamate_bias: float = 0.0 # -1.0 (inhibitorisch) bis +1.0 (exzitatorisch)
    metabolic_budget: float = 1.0   # 0.0 - 1.0: Verfügbare CPU-/Energie-Kapazität
