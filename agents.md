# AGENTS.md – Architektur-Regeln für ASTRA_GENESYS

## Kern-Prinzipien
1. **Zero-Allocation zur Laufzeit:** Im inneren Simulationstakt (`cycle.py` und `pool.py`) dürfen keine Python-Objekte, Listen oder Dictionaries dynamisch erzeugt werden. Alle Arrays werden beim Initialisieren fest allokiert.
2. **Structure of Arrays (SoA):** Zellzustände werden strikt als flache, zusammenhängende 1D-NumPy-Arrays gespeichert, damit sie in den L1/L2-Cache passen.
3. **Keine Garbage-Collection für Apoptose:** Zelltod wird ausschließlich über das Zurücksetzen des `alive`-Flags und die Rückgabe des Index an den `free_stack` (Free-List) abgebildet.
4. **Entkopplung von ASTRA_Glia:** `ASTRA_GENESYS` darf keine direkten Imports aus `ASTRA_Glia` enthalten. Die Kommunikation erfolgt ausschließlich über das `NicheSignal`-Interface.

## Verifikation vor Abschluss jeder Aufgabe
- Führe `pytest` aus. Alle Tests müssen grün sein.
- Prüfe mit `benchmarks/stress_test.py`, dass bei 10.000 Ticks kein Speicherzuwachs entsteht.
