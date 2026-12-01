import time
import numpy as np
from genesys.soma import SomaController
from genesys.pool import PHASE_DEAD, PHASE_MATURE


def main():
    # 1. Controller mit Zielgröße 50 Neuronen initialisieren
    soma = SomaController(target_neurons=50, pool_capacity=1024)

    print("Phase 1: Aufbau bis zum Zielwert (50 reife Neuronen)...")
    for tick in range(1, 121):
        # Simuliere normale Systemlast (20 % CPU) und ausgeglichene Erregung
        stats = soma.step(error_rate=0.05, excitation_level=0.5, cpu_load=0.2)

        # In Tick 60 simulieren wir einen Ausfall: 25 reife Neuronen sterben!
        if tick == 60:
            mature_indices = np.where(soma.pool.phase == PHASE_MATURE)[0]
            killed = mature_indices[:25]
            for idx in killed:
                soma.pool.phase[idx] = PHASE_DEAD
                soma.pool.free_top += 1
                soma.pool.free_stack[soma.pool.free_top] = idx
            print("\n>>> SCHADEN IN TICK 60: 25 reife Neuronen zerstört! Self-Healing startet... <<<\n")

        if tick % 10 == 0:
            print(
                f"Tick {tick:03d} | Reife Neuronen: {stats['mature']:2d}/50 | "
                f"Neuroblasten: {stats['neuroblasts']:2d} | Ruhende qNSC: {stats['qnsc']:2d} | "
                f"Wnt-Signal: {stats['wnt']:.2f}"
            )


if __name__ == "__main__":
    main()
