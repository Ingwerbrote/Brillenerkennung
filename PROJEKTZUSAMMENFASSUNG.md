# Projektzusammenfassung: Brillenerkennung (Ist-Stand & Gesamtsystem-Einordnung)

> **Zweck dieses Dokuments:** Dieses Dokument gibt einer anderen KI (oder neuen Projektbeteiligten) eine präzise, faktenbasierte Einschätzung des Projekts **Brillenerkennung** – sowohl bezüglich des **aktuellen Code-Stands in diesem Repository** als auch seiner **Einordnung in das geplante Gesamtsystem**.

---

## 1. Strategischer Gesamtkontext (Wichtig für die Projektbewertung)

Bei der Bewertung dieses Repositories ist eine zentrale Architektur-Tatsache entscheidend:

**Dieses Repository deckt aktuell im Wesentlichen nur eine von vier gleichwertigen Säulen ab – nämlich die klassische Bildverarbeitung.**

Im angestrebten Endprodukt nehmen alle vier Teilbereiche einen **vergleichbar großen Umfang und Stellenwert** ein:

| System-Säule | Rolle im Gesamtsystem | Geschätzter Anteil am Endsystem | Aktueller Stand in diesem Repo |
| :--- | :--- | :---: | :--- |
| **1. Klassische Bildverarbeitung (CV)** | Deterministische, nachvollziehbare Verifikation von Bildausschnitten (Vorverarbeitung, Kanten, Konturen/Ellipsen/Hu-Momente, Hough-Geometrie) | ~25 % | **Kernfokus dieses Repos** (Architektur steht, Teilbereiche implementiert, Rest Stubs/WIP) |
| **2. KI-Part** | KI-gestützte Detektion/Vorschlag von Kandidatenregionen (`image_croper`), ggf. vorgeschaltete dynamische Kalibrierungspipeline | ~25 % | **Nur Schnittstellen-Stub** (`image_croper.py`), noch kein ML/DL-Stack oder Modell |
| **3. Orchestrierung** | Koordination von Bildeingabe, KI-Detektion, paralleler CV-Verifikation, Profil-/Kalibrierungsverwaltung, Ergebnisaggregation & Fehlerbehandlung | ~25 % | **Grundgerüst vorhanden** (`orchestrator.py`, `main.py`), noch nicht lauffähig integriert |
| **4. UI / UX** | Benutzerführung, Ergebnisvisualisierung (Overlays, Konfidenz, Begründung), interaktive Parameter-/Profil-Kalibrierung, Debug-Inspektion | ~25 % | **Nicht vorhanden** (nur `debug_visualizer.py` als WIP-Ansatz & `cv2.imshow`/Matplotlib im Test) |

**Fazit für die Einschätzung:** Wer nur die aktuellen ~300 Zeilen Code betrachtet, unterschätzt die Gesamtkomplexität massiv. Die klassische CV-Pipeline ist bewusst nur das *Verifikations-Backbone* innerhalb einer deutlich größeren Gesamtarchitektur aus **KI + Orchestrierung + UI/UX + Klassischer CV**.

---

## 2. Projektziel & Fachliche Idee

Das Projekt verfolgt einen **hybriden Zwei-Stufen-Ansatz** zur Brillenerkennung:
1. **Kandidatensuche (zukünftiger KI-Part):** Ein vorgeschaltetes Modul (`image_croper`) identifiziert in einem Gesamtbild potenzielle Brillenbereiche (`ImageCrop`-Ausschnitte).
2. **Klassische Verifikation (aktueller Fokus dieses Repos):** Jeder Ausschnitt wird unabhängig und parallel (`ThreadPoolExecutor`) durch eine 4-stufige klassische Computer-Vision-Pipeline (`Verificator`) geprüft, um anhand geometrischer Merkmale (Konturen, Ellipsen, Hu-Momente, Hough-Transformation zur Überbrückung verdeckter Strukturen und Linsen-Paar-Geometrie) eine binäre Entscheidung (`is_glasses`) samt `confidence_score` und Begründung (`notes`) zu liefern.
3. **Konfigurierbarkeit & Debug-Transparenz:** Alle Hyperparameter werden zentral gebündelt (`VerificationParameters`), können als JSON-Profil gespeichert/geladen und perspektivisch durch eine Kalibrierungspipeline angepasst werden. Über Debug-Vergleichstafeln (`debug_visualizer.py`) sollen Zwischenschritte nachvollziehbar gemacht werden.

---

## 3. Aktueller Technischer Stand & Verzeichnisstruktur

### 3.1 Tech-Stack & Setup
- **Sprache / Runtime:** Python (lokale `.venv` mit Python 3.13 laut `__pycache__`-Artefakten).
- **Abhängigkeiten ([requirements.txt](file:///c:/Projects/Brillenerkennung/requirements.txt)):** `numpy`, `opencv-python`, `matplotlib` (zusätzlich wird `pytest` für Tests eingesetzt, ist aber noch nicht in `requirements.txt` gelistet).
- **Git-Status:** Nach dem letzten Commit (`dab6a4b Architecture complete`) befindet sich das Repo in einer laufenden Umstrukturierung: Root-Dateien wurden in `src/` verschoben (noch nicht committet), und parallel wurde mit Detail-Implementierungen sowie Tests begonnen.

### 3.2 Dateistruktur & Implementierungsstatus

```text
Brillenerkennung/
├── README.md                                       # Kurze Setup-Anleitung (.venv, pip)
├── requirements.txt                                # numpy, opencv-python, matplotlib
├── Eingabebilder/config/active_profile.json        # Leere Profildatei (0 Bytes)
├── glasses_verrification/raw_inputs/DSCF0459.JPG   # Beispiel-/Testbild
├── src/
│   ├── main.py                                     # Einstiegspunkt (Skelett)
│   ├── orchestrator.py                             # Zentraler Ablaufkoordinator (Skelett)
│   ├── models.py                                   # Datenmodelle (Dataclasses)
│   ├── parameters.py                               # Hyperparameter & JSON-Serialisierung
│   ├── image_croper/
│   │   └── image_croper.py                         # Platzhalter für KI-Regionenerkennung (Stub)
│   └── verificator/
│       ├── verificator.py                          # Pipeline-Kapselung pro Crop (Skelett)
│       ├── debug_visualizer.py                     # Thread-sichere Debug-Strips (WIP/abgeschnitten)
│       └── pipeline_stages/
│           ├── __init__,py                         # Tippfehler im Dateinamen (Komma statt Punkt)
│           ├── preprocessing.py                    # Stage 1: IMPLEMENTIERT
│           ├── edge_detection.py                   # Stage 2: BASIS IMPLEMENTIERT
│           ├── feature_extraction.py               # Stage 3: Stub
│           └── hough_verification.py               # Stage 4: Stub
└── test/
    ├── image_croper/                               # Leer
    └── verrificator/
        ├── test_verificator.py                     # Leer (0 Bytes)
        └── pipeline/
            └── test_preprocessing.py               # Manueller/automatisierter Test für Stage 1
```

---

## 4. Detailanalyse der vorhandenen Komponenten

### 4.1 Datenmodelle & Parameter
- **[src/models.py](file:///c:/Projects/Brillenerkennung/src/models.py):**
  - `ImageCrop(frozen=True)`: `delta_x`, `delta_y`, `width`, `height`.
  - `ExtractedFeatures`: `contours`, `fitted_elipses`, `hu_moments`, `scale_factor`.
  - `VerificationResult`: `crop_info`, `is_glasses`, `confidence_score`, `notes`, `debug_panel_path`.
- **[src/parameters.py](file:///c:/Projects/Brillenerkennung/src/parameters.py):**
  - Bündelt `DebugParams`, `PreprocessingParameters`, `EdgeDetectionParameters`, `FeatureExtractionParameters`, `HoughVerificationParameters` in der Hauptklasse `VerificationParameters` inkl. `save_to_json()` und `load_from_json()`.
  - Die Parameter zeigen bereits die geplante Verifikationslogik: CLAHE + Bilateralfilter, adaptives Canny + morphologisches Closing, Konturfilterung nach Punktanzahl & Flächenverhältnis + Referenz-Hu-Momente, Hough-Linien / Generalized Hough sowie Prüfung von Linsen-Größenverhältnis (`max_lens_size_ratio`) und Orientierungsdifferenz (`max_orientation_diff`).

### 4.2 Klassische Bildverarbeitungs-Pipeline (`src/verificator/`)
1. **Stage 1 – Vorverarbeitung ([preprocessing.py](file:///c:/Projects/Brillenerkennung/src/verificator/pipeline_stages/preprocessing.py)) – *Implementiert*:**
   - Proportionale Skalierung auf `target_max_dim` (Standard `350`) mit `INTER_AREA` (Downscaling) bzw. `INTER_CUBIC` (Upscaling) inkl. Rückgabe von `scale_factor`.
   - Grauwertkonvertierung (`BGR2GRAY`).
   - Lokale Kontrastoptimierung mittels **CLAHE** mit dynamischer Kachelgrößen-Begrenzung für sehr schmale Crops.
   - Kantenschonende Glättung via **Bilateralfilter**.
   - Optionale Rückgabe von `PreprocessingDebugData` (`resized_bgr`, `raw_gray`, `clahe_gray`, `filtered_gray`).
2. **Stage 2 – Kantendetektion ([edge_detection.py](file:///c:/Projects/Brillenerkennung/src/verificator/pipeline_stages/edge_detection.py)) – *Basis implementiert*:**
   - Normalisierung auf `uint8` und `cv2.Canny` mit `apertureSize` und `L2gradient`.
   - Optionaler Median-basierter Fallback (`0.66 * median`, `1.33 * median`), falls Schwellwerte `None` sind.
   - *Noch offen:* Verknüpfung mit `canny_sigma`, `min_lower_threshold` und dem in `EdgeDetectionParameters` vorgesehenen `use_morph_closing` / `morph_kernal_size` sowie Erzeugung einer Debug-Datenstruktur (`EdgeDebugData`).
3. **Stage 3 – Merkmalsextraktion ([feature_extraction.py](file:///c:/Projects/Brillenerkennung/src/verificator/pipeline_stages/feature_extraction.py)) – *Stub*:**
   - Signatur `extract_edge_features(edge_map, scale_factor, params) -> ExtractedFeatures` vorhanden; soll Konturen, gefittete Ellipsen und Hu-Momente extrahieren.
4. **Stage 4 – Hough-Verifikation ([hough_verification.py](file:///c:/Projects/Brillenerkennung/src/verificator/pipeline_stages/hough_verification.py)) – *Stub*:**
   - Signatur `verify_hough_features(edge_map, edge_features, params) -> tuple[bool, float, str]` vorhanden; soll verdeckte Strukturen per Hough-Transformation überbrücken und die Gesamtplausibilität einer Brillenform bewerten.
5. **Debug-Visualisierung ([debug_visualizer.py](file:///c:/Projects/Brillenerkennung/src/verificator/debug_visualizer.py)) – *WIP / Unvollständig*:**
   - Geplant ist ein 5-stufiges Vergleichspanel (`save_debug_strip`) zur thread-sicheren Ablage der Zwischenergebnisse; Implementierung bricht derzeit in Zeile 51 ab.

### 4.3 Orchestrierung & Einstiegspunkt (`src/orchestrator.py`, `src/main.py`)
- **[src/orchestrator.py](file:///c:/Projects/Brillenerkennung/src/orchestrator.py):** Lädt per OpenCV ein Eingabebild, ruft den Kandidatendetektor auf und startet für alle erkannten Ausschnitte eine parallele Verifikation über `ThreadPoolExecutor`.
- **[src/main.py](file:///c:/Projects/Brillenerkennung/src/main.py):** Lädt optional ein JSON-Parameterprofil, instanziiert den `Orchestrator`, verarbeitet ein Beispielbild und gibt die Ergebnisse auf der Konsole aus.

### 4.4 KI-Kandidatendetektion (`src/image_croper/image_croper.py`)
- **[src/image_croper/image_croper.py](file:///c:/Projects/Brillenerkennung/src/image_croper/image_croper.py):** Aktuell nur ein unvollständiger Klassen-Stub (`class image_croper`) ohne Implementierung, Modellwahl oder Inferenzlogik.

---

## 5. Bekannte Lücken & Inkonsistenzen im aktuellen Code (Work-in-Progress)

Da sich das Repo mitten im Refactoring (Umzug in `src/` und Ausbau der Pipeline) befindet, bestehen aktuell mehrere Integrationsbrüche, die vor dem ersten End-to-End-Lauf bereinigt werden müssen:

1. **Paket- & Import-Struktur:**
   - In `src/`, `src/verificator/` und `src/image_croper/` fehlen `__init__.py`-Dateien; in `pipeline_stages/` heißt die Datei `__init__,py` (Komma statt Punkt).
   - Gemischte Imports: `from src.models import ...` (`orchestrator.py`, `verificator.py`) vs. `from parameters import ...` (`preprocessing.py`, `edge_detection.py`, `debug_visualizer.py`).
2. **Schnittstellen-Abweichungen (nach Teil-Refactoring):**
   - `orchestrator.py` und `verificator.py` importieren `PipelineParameters`, in `src/parameters.py` heißt die Klasse jedoch `VerificationParameters` (zudem fehlt ein Sub-Config-Feld `image_croper`).
   - `HoughVerificationParameters` in `src/parameters.py` fehlt der `@dataclass`-Dekorator, und `VerificationParameters.load_from_json()` verschachtelt geladene JSON-Dicts noch nicht zurück in Sub-Dataclasses.
   - `preprocess_crop()` gibt inzwischen ein 3-Tupel `(filtered_gray, scale_factor, debug_data)` zurück, während `verificator.py` und `test_preprocessing.py` noch ein 2-Tupel erwarten.
   - `edge_detection.py` liest `low_threshold` / `high_threshold` statt der in `EdgeDetectionParameters` definierten Felder (`canny_sigma`, `min_lower_threshold`, `use_morph_closing`, `morph_kernal_size`); `debug_visualizer.py` erwartet dort eine noch nicht definierte `EdgeDebugData`-Klasse.
   - `verificator.py` importiert `verify_with_hough_transform`, in `hough_verification.py` heißt die Funktion `verify_hough_features`.
   - `ImageCrop` speichert nur Koordinaten (`delta_x`, `delta_y`, `width`, `height`), `orchestrator.py` greift aber auf `crop.image_bgr` zu und `main.py` auf `crop_info.x` / `crop_info.y`.
   - `orchestrator.py` importiert `detect_candidates_regions` als Modulfunktion, in `image_croper.py` ist sie (unvollständig) als Methode von `class image_croper` angelegt.
3. **Syntax-/Flüchtigkeitsfehler in WIP-Dateien:**
   - `verificator.py`: `if crop_image_bgr in None:` (statt `is None`).
   - `debug_visualizer.py`: `img.cropy()` (statt `.copy()`), `np.unit8` (statt `np.uint8`), `PreprozessingDebugData` (statt `PreprocessingDebugData`).
   - Pfadabweichungen in `main.py` (`glasses_verification/raw_inputs`, `configs/active_profile.json`) gegenüber den vorhandenen Ordnern (`glasses_verrification/raw_inputs`, `Eingabebilder/config/active_profile.json`).

---

## 6. Einordnung der 4 gleichwertigen Projekt-Säulen für die Gesamtaufwandsschätzung

Um das Gesamtprojekt realistisch zu bewerten, muss jede der vier Säulen separat betrachtet werden:

### Säule 1: Klassische Bildverarbeitung (aktuelles Repo – Teilfortschritt)
- **Vorhanden:** Architektur, Parameterdesign, Preprocessing (Skalierung, CLAHE, Bilateralfilter), Canny-Grundgerüst.
- **Offen:** Adaptives Canny + Morphologie, `feature_extraction` (Konturen, Ellipsen-Fitting, Hu-Momente), `hough_verification` (Hough-Linien / Generalized Hough, Geometrie-Heuristik für Brillenpaare, Scoring), Kalibrierungslogik, vollständiger `debug_visualizer`, automatisierte Unit- & Integrations-Tests mit Positiv-/Negativ-Datensätzen.

### Säule 2: KI-Part (im Zielsystem gleich groß – aktuell 0 % implementiert)
- **Bedeutung:** Herzstück für die robuste Lokalisierung potenzieller Brillenbereiche (`image_croper`) unter realen Bedingungen (verschiedene Perspektiven, Beleuchtung, Hintergründe, Teilverdeckungen) – potenziell ergänzt um KI-gestützte Vorfilterung, Kalibrierung oder Hybrid-Scoring.
- **Offener Umfang:** Modellauswahl & Architektur (z. B. Objektdetektion / Landmark- oder Face-ROI-Pipeline), Trainings-/Validierungsdatensatz-Aufbau & Annotation, Trainings-/Evaluations-Pipeline, Inferenz-Integration (z. B. PyTorch / ONNX Runtime), Performance-Optimierung (Latenz/CPU/GPU) sowie Abgleich mit dem klassischen Verificator.

### Säule 3: Orchestrierung (im Zielsystem gleich groß – aktuell Grundgerüst)
- **Bedeutung:** Verbindet KI-Detektion, klassische Verifikation, Kalibrierung, Profilverwaltung und UI/API zu einem stabilen Gesamtsystem.
- **Offener Umfang:** Saubere Schnittstellen zwischen KI-Output und CV-Input (inkl. Crop-Extraktion aus dem Originalbild, Koordinaten-Mapping, Batch-/Stream-Verarbeitung), Konfigurations- und Kalibrierungspipeline, asynchrones/paralleles Task-Management, strukturiertes Logging, Metriken/Telemetry, Persistenz von Ergebnissen & Debug-Artefakten, Fehler- und Fallback-Strategien.

### Säule 4: UI / UX (im Zielsystem gleich groß – aktuell nicht vorhanden)
- **Bedeutung:** Macht das System für Endnutzer und Entwickler/Kalibrierer bedienbar und erklärbar.
- **Offener Umfang:** Interaktive Oberfläche (Desktop-GUI oder Web-App) für Bild-/Batch-Upload oder Live-Input, Visualisierung der erkannten Bounding Boxes mit Konfidenzscore und textlicher Begründung (`notes`), interaktive Inspektion der Pipeline-Zwischenstufen (auf Basis von `debug_visualizer`), UI zur Parameter-Anpassung und Verwaltung von Kalibrierungsprofilen (`active_profile.json`), Feedback-Schleifen (z. B. Korrektur von Fehlklassifikationen).

---

## 7. Realistische Einschätzung des Reifegrads

- **Aktueller Stand:** Frühe Entwicklungsphase / Architektur-Prototyp der **klassischen Bildverarbeitungskomponente**. End-to-End noch nicht ausführbar; einzig `preprocessing.py` ist funktional ausgearbeitet und getestet.
- **Gesamtprojekt-Fortschritt (bezogen auf alle 4 gleich großen Säulen):** Sehr frühes Stadium (~5–10 % des Gesamtsystems). Die konzeptionelle Trennung zwischen KI-Kandidatensuche, klassischer Verifikation, zentraler Orchestrierung und Debug-/Parameter-Infrastruktur ist jedoch bereits klar im Architekturdesign angelegt und bietet eine sinnvolle Basis für den schrittweisen Ausbau aller vier Säulen.
