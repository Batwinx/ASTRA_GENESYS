import sys
from pathlib import Path

# ZUERST den Hauptordner (ASTRA_genesys) zum Suchpfad hinzufügen:
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

# ERST DANACH die eigenen Module aus genesys importieren:
import time
import tracemalloc
import numpy as np
from genesys.affinity import pin_to_quietest_core
from genesys.soma import SomaController
from genesys.pool import (
    PHASE_DEAD, PHASE_G0_QNSC, PHASE_IPC,
    PHASE_NEUROBLAST, PHASE_MATURE
)



def render_bar(value: int, maximum: int, width: int = 25) -> str:
    ratio = min(1.0, max(0.0, value / max(1, maximum)))
    filled = int(ratio * width)
    return "█" * filled + "░" * (width - filled)


def main():
    DURATION_SECONDS = 300.0  # 5 Minuten Dauerbetrieb
    TARGET_NEURONS = 200
    POOL_CAPACITY = 2048

    core_info = pin_to_quietest_core(background_mode=True)
    soma = SomaController(target_neurons=TARGET_NEURONS, pool_capacity=POOL_CAPACITY)
    rng = np.random.default_rng(42)

    # Vorwärmen (Numba JIT-Kompilierung vor dem Start der 300 Sekunden)
    soma.step()

    tracemalloc.start()
    mem_start, _ = tracemalloc.get_traced_memory()
    activity_scores = np.ones(POOL_CAPACITY, dtype=np.float32)

    total_killed = 0
    total_pruned = 0
    tick = 0

    t_start = time.perf_counter()
    last_ui_update = t_start

    print("\033[2J\033[H", end="")
    print(
        f"=== ASTRA_GENESYS 300s DAUER-STRESSTEST | Auto-Core: Phys #{core_info['physical_core']} "
        f"(Thread #{core_info['logical_core']}, Last vorher: {core_info['initial_load_pct']:.1f}%) ===\n"
    )

    while True:
        now = time.perf_counter()
        elapsed = now - t_start
        if elapsed >= DURATION_SECONDS:
            break

        tick += 1

        # 1. Chaotische Umwelt: Wellen aus hohem Fehler und CPU-Last
        wave = 0.5 + 0.5 * np.sin(tick / 400.0)
        error_rate = float(np.clip(0.1 + 0.4 * wave + rng.normal(0, 0.05), 0.0, 1.0))
        cpu_load = float(np.clip(0.2 + 0.3 * np.cos(tick / 300.0), 0.05, 0.85))
        excitation = float(np.clip(0.5 + 0.3 * np.sin(tick / 250.0), 0.0, 1.0))

        # 2. Alle 150 Ticks: Simulierter "Schlaganfall" (bis zu 35 reife Neuronen sterben)
        if tick % 150 == 0:
            mature_idx = np.flatnonzero(soma.pool.phase == PHASE_MATURE)
            if len(mature_idx) > 10:
                kill_count = min(len(mature_idx), int(rng.integers(10, 35)))
                victims = rng.choice(mature_idx, size=kill_count, replace=False)
                for idx in victims:
                    soma.pool.phase[idx] = PHASE_DEAD
                    soma.pool.free_top += 1
                    soma.pool.free_stack[soma.pool.free_top] = idx
                total_killed += kill_count

        # 3. Alle 50 Ticks: Selbstoptimierung (10 % der Slots dauerhaft ungenutzt -> Pruning)
        if tick % 50 == 0:
            activity_scores[:] = 0.9
            activity_scores[::10] = 0.05
            before_mature = int(np.sum(soma.pool.phase == PHASE_MATURE))
            stats = soma.step(error_rate, excitation, cpu_load, activity_scores)
            after_mature = stats["mature"]
            if after_mature < before_mature:
                total_pruned += (before_mature - after_mature)
        else:
            stats = soma.step(error_rate, excitation, cpu_load)

        # 4. Live-Monitor alle 0,5 Sekunden aktualisieren (maximale CPU-Rechenzeit!)
        if (now - last_ui_update) >= 0.5:
            last_ui_update = now
            ticks_per_sec = tick / elapsed
            mem_now, _ = tracemalloc.get_traced_memory()
            mem_delta_kb = (mem_now - mem_start) / 1024.0

            qnsc = int(np.sum(soma.pool.phase == PHASE_G0_QNSC))
            ansc = int(np.sum((soma.pool.phase >= 2) & (soma.pool.phase <= 5)))
            ipc = int(np.sum(soma.pool.phase == PHASE_IPC))
            nb = int(np.sum(soma.pool.phase == PHASE_NEUROBLAST))
            mature = stats["mature"]
            used_slots = POOL_CAPACITY - (soma.pool.free_top + 1)
            cache_kb = (POOL_CAPACITY * 25) / 1024.0
            max_gen = int(np.max(soma.pool.generation))

            print("\033[3;1H", end="")
            print(f"Laufzeit    : [{render_bar(int(elapsed), int(DURATION_SECONDS), 30)}] {elapsed:5.1f} / {DURATION_SECONDS:.0f} s      ")
            print(f"Durchsatz   : {tick:,} Ticks | {ticks_per_sec:,.0f} Ticks/Sekunde          ")
            print(f"Cache-Größe : ~{cache_kb:.1f} KB (L1-Cache) | RAM-Delta: {mem_delta_kb:+.2f} KB   ")
            print("-" * 66)
            print(f"Reife Neuronen : [{render_bar(mature, TARGET_NEURONS)}] {mature:3d} / {TARGET_NEURONS}")
            print(f"Neuroblasten   : [{render_bar(nb, TARGET_NEURONS)}] {nb:3d}")
            print(f"Progenitor IPC : [{render_bar(ipc, TARGET_NEURONS)}] {ipc:3d}")
            print(f"Stammzellen    : {qnsc:2d} ruhend (qNSC) | {ansc:2d} aktiv im Zyklus (G1-M)   ")
            print("-" * 66)
            print(f"Wnt-Aktivierung: {stats['wnt']:.2f} | Belegte Pool-Slots: {used_slots}/{POOL_CAPACITY}   ")
            print(f"Zerstört (Schaden): {total_killed:,} | Abgebaut (Pruning): {total_pruned:,}      ")
            print(f"Älteste Zell-Linie: Generation #{max_gen:,}                         ")

    tracemalloc.stop()
    print(f"\n300-Sekunden-Stresstest abgeschlossen! Gesamt: {tick:,} Ticks ({tick / DURATION_SECONDS:,.0f} Ticks/s).")



if __name__ == "__main__":
    main()
