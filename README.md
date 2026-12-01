# ASTRA_GENESYS

*Bio-inspirierte Self-Healing- und Selbstoptimierungs-Engine mit L1-Cache-residentem Stammzell-Pool · Bio-inspired self-healing and self-optimizing engine with an L1-cache-resident stem cell pool*

🇩🇪 Deutsch · 🇬🇧 English *(Summary below)*

---

# ASTRA_GENESYS_Warum?
Normale Entwickler hören einen Vortrag über Agentic Engineering und machen sich Notizen.
Ich hörte einen Vortrag über Agentic Engineering und beschloss, eine L1-cache-residente Neurogenese-Engine mit biologischem Zellzyklus, Apoptose-Recycling, Self-Healing und automatischem Pruning zu bauen.
Rückblickend betrachtet war das vermutlich nicht die effizienteste Nutzung eines Vormittags.
Andererseits existiert jetzt ASTRA_GENESYS.
Die Engine untersucht, wie sich Prinzipien der adulten Neurogenese auf adaptive Softwaresysteme übertragen lassen. Stammzellen werden aktiviert, neue Neuronen entstehen bei Bedarf, fehlerhafte Strukturen werden entfernt und Ressourcen konsequent recycelt.
Kurz gesagt: Es ist das Ergebnis der Frage:
"Was passiert, wenn man Neugier, Biologie, Performance-Optimierung und zu wenig Selbstkontrolle kombiniert?"


# ASTRA_GENESYS_WHY?
Most developers listen to a talk about Agentic Engineering and take notes.
I listened to a talk about Agentic Engineering and decided to build an L1-cache-resident neurogenesis engine with a biological cell cycle, apoptosis recycling, self-healing capabilities, and automatic pruning.
In hindsight, this was probably not the most efficient use of a morning.
On the other hand, ASTRA_GENESYS now exists.
The project explores how principles of adult neurogenesis can be translated into adaptive software systems. Stem cells activate when needed, new neurons emerge to restore lost functionality, faulty structures are removed, and computational resources are continuously recycled.
In short, it is the result of asking:
"What happens when curiosity, biology, performance optimization, and a complete lack of self-restraint collide?"


## Was es kann

**ASTRA_GENESYS** ist eine eigenständige, extrem ressourcenschonende Meta-Regelungs- und Regenerations-Engine auf Basis der **adulten Neurogenese**. Sie verwaltet Populationen künstlicher Neuronen und Vorläuferzellen über einen vollständigen biologischen Zellzyklus (**G0 → G1 → S → G2 → M → IPC → Neuroblast → Reifes Neuron**) inklusive Kontrollpunkten (Checkpoints) und Apoptose-Recycling.

Das gesamte System ist datenorientiert (**Structure of Arrays**) aufgebaut, läuft ohne dynamische Speicherallokation im **L1/L2-Cache** eines einzelnen, automatisch gewählten CPU-Kerns und erzeugt im Dauerbetrieb nahezu keine spürbare Systemlast (~3–4 % auf Multi-Core-CPUs). Über die entkoppelte **`NicheBridge`** lässt es sich nahtlos als regeneratives Rückgrat an Spiking Neural Networks (wie **[ASTRA_Glia](https://github.com)**) oder andere adaptive Agenten-Systeme andocken.

### Kernfunktionen
* **Biologischer Zellzyklus & Checkpoints (`genesys/cycle.py`).** Ruhende Stammzellen (`qNSC`) werden nur bei echtem Bedarf (`Wnt > Notch`) und ausreichendem Energie-Budget (`metabolic_budget`) aktiviert. Fehlerhafte Kopien oder überflüssige Zellen werden per **Apoptose** abgebaut.
* **Zero-Allocation & L1-Cache-Residenz (`genesys/pool.py`).** Alle Zellzustände liegen in flachen, zusammenhängenden NumPy-Arrays (~25 Bytes pro Zelle). Zelltod und Zellteilung arbeiten über einen O(1)-Free-List-Stack ohne Garbage-Collector-Pausen.
* **Self-Healing & Plastizitäts-Lernen (`genesys/tissue.py`).** Nach einem Ausfall (Läsion) wandern frische, hochplastische Neuroblasten in die Lücke, erlernen das verlorene Signalmuster schnell neu und frieren ihre Gewichtungen bei Reifung stabil ein.
* **Selbstoptimierungs-Pruning (`genesys/soma.py`).** Dauerhaft inaktive oder fehlerhafte Knoten werden nach einer Schonfrist automatisch abgebaut und ihre Cache-Slots recycelt.
* **Unspürbarer Hintergrundbetrieb (`genesys/affinity.py`).** Erkennt automatisch den am wenigsten ausgelasteten physischen CPU-Kern (unter Aussparung von Core 0) und pinnt den Rechenthread für maximale Cache-Lokalität.
* **Entkoppelte Astrozyten-Brücke (`genesys/bridge.py`).** Übersetzt Calcium-Telemetrie (`Gain`, `Homöostase`, `Konsolidierung`) in konkrete Struktur-Direktiven (`spawn_excitatory`, `spawn_inhibitory`, `prune_count`).

---

## English Overview

**ASTRA_GENESYS** is a standalone, L1-cache-resident self-healing and self-optimization engine modeled after adult hippocampal neurogenesis. Compiled via Numba (`@njit`) over Structure-of-Arrays buffers with O(1) free-list apoptosis recycling, it runs at ~6,000+ ticks/sec on a single auto-pinned CPU core with zero runtime heap allocations. It decouples structural regeneration from target networks via `NicheBridge`, making it directly pluggable into **[ASTRA_Glia](https://github.com)** or other neuromorphic architectures.

---
![Architektur](diagram.svg)
---
## Voraussetzungen & Installation

* Python 3.11+
* `numpy`, `numba`, `psutil`, `pytest`

```powershell
git clone https://github.com/Batwinx/ASTRA_GENESYS.git
cd ASTRA_GENESYS
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## Schnellstart & Tests

### 1. Automatisierte Tests ausführen
Prüft Checkpoints, Selbstheilung nach Läsion, Zero-Allocation im Hot-Loop und funktionale Wiederherstellung:
```powershell
pytest -v
```

### 2. Self-Healing-Lern-Demo starten
Simuliert das Erlernen eines Signals, zerstört 60 % der reifen Neuronen und zeigt die automatische Regeneration:
```powershell
python run_learning_demo.py
```

### 3. 300-Sekunden-Cache-Stresstest
Testet Dauerstabilität, Durchsatz (~6.000 Ticks/s) und konstanten Speicherverbrauch über 1.783.257 Ticks und 284.550 recycelten Zellen:
```powershell
python -m benchmark.stress_test
```
1.783.257 Ticks und 284.550 recycelten Zellen
---

## Projektstruktur

```text
ASTRA_GENESYS/
├── AGENTS.md                 # Architektur-Leitplanken für KI-gestützte Entwicklung
├── README.md                 # Projektdokumentation
├── requirements.txt          # Abhängigkeiten (numpy, numba, psutil, pytest)
├── run_demo.py               # Basis-Demo für Populations-Regeneration
├── run_learning_demo.py      # Demo für Signal-Lernen & Funktionsübernahme nach Zelltod
├── genesys/
│   ├── __init__.py
│   ├── affinity.py           # Automatische CPU-Kern-Wahl (Core-Pinning)
│   ├── bridge.py             # Entkoppelte Schnittstelle für Astrozyten-Telemetrie
│   ├── cycle.py              # Numba-kompilierte Zellzyklus-State-Machine
│   ├── niche.py              # Nischensignal-Datenmodell (Notch, Wnt, GABA/Glutamat)
│   ├── pool.py               # L1-Cache-Speicherpool & O(1)-Apoptose-Recycling
│   ├── soma.py               # Closed-Loop Self-Healing- & Pruning-Controller
│   └── tissue.py             # Synaptische Nutzlast & plastizitätsbasiertes Lernen
├── benchmark/
│   └── stress_test.py        # 300-Sekunden-Live-Stresstest mit RAM-Tracking
└── tests/
    └── test_genesys_core.py  # Pytest-Schutzschilder für Invarianten & Heilung
```
## Lizenz

GNU AGPL-3.0. Wer den Code verwendet oder ändert, muss sein Projekt unter derselben Lizenz offenlegen, auch wenn es nur als Online-Dienst läuft.
