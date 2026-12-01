import ctypes
import os
import sys
import psutil


def pin_to_quietest_core(background_mode: bool = True) -> dict:
    """
    Sucht automatisch den am wenigsten ausgelasteten CPU-Kern (unter Aussparung
    von Core 0 für Windows-Interrupts) und bindet den Prozess daran.
    """
    logical_count = os.cpu_count() or 1
    physical_count = psutil.cpu_count(logical=False) or logical_count
    has_smt = logical_count > physical_count

    # Kurze Messung der aktuellen Auslastung pro logischem Kern (100 ms)
    per_core_load = psutil.cpu_percent(interval=0.1, percpu=True)

    # Kandidaten filtern: Bei >= 4 logischen Kernen sparen wir Core 0 (und SMT-Partner) aus,
    # damit das Betriebssystem und die UI ungestört bleiben.
    if logical_count >= 4:
        reserved = {0, 1} if has_smt else {0}
        # Bei SMT bevorzugen wir gerade IDs (primäre physische Threads: 2, 4, 6, ...)
        candidates = [
            i for i in range(logical_count)
            if i not in reserved and (not has_smt or i % 2 == 0)
        ]
    else:
        candidates = list(range(logical_count))

    # Kern mit der niedrigsten aktuellen Auslastung wählen
    best_core = min(candidates, key=lambda idx: per_core_load[idx])
    initial_load = per_core_load[best_core]

    # Prozess an diesen einen Kern binden (für maximale L1/L2-Cache-Residenz)
    p = psutil.Process()
    p.cpu_affinity([best_core])

    # Optional: Priorität leicht absenken, damit Vordergrund-Apps nie ruckeln
    if background_mode:
        if sys.platform == "win32":
            p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        else:
            p.nice(5)

    return {
        "logical_core": best_core,
        "physical_core": best_core // 2 if has_smt else best_core,
        "initial_load_pct": initial_load,
        "total_logical": logical_count,
    }
