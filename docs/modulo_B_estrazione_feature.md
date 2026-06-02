# Modulo B — Estrazione Feature con MediaPipe Face Mesh

**Progetto:** Driver Fatigue & Attention Monitoring  
**Esame:** AI-Lab  
**Data di implementazione:** 02/06/2026  
**File coinvolti:** `src/detector.py`, `src/main.py` (aggiornato), `src/config.py`

---

## 1. Obiettivo del Modulo

Il Modulo B costituisce il **cuore computazionale** della pipeline di rilevamento. Prende in input i frame RGB pre-processati dal Modulo A e produce due metriche geometriche scalari per ogni frame:

| Metrica | Cosa misura | Soglia |
|---|---|---|
| **EAR** (Eye Aspect Ratio) | Grado di apertura degli occhi | `< EAR_THRESHOLD = 0.25` → chiuso |
| **MAR** (Mouth Aspect Ratio) | Grado di apertura della bocca | `> MAR_THRESHOLD = 0.65` → sbadiglio |

Queste metriche saranno passate al Modulo C per la logica temporale con buffer deque.

---

## 2. Riferimento Scientifico

> Soukupová, T. & Čech, J. (2016). **Real-Time Eye Blink Detection using Facial Landmarks.**  
> 21st Computer Vision Winter Workshop (CVWW), Rimske Toplice, Slovenia.

La formula EAR proposta in questo paper è lo standard de facto per il rilevamento della chiusura degli occhi con landmark facciali. Il Modulo B la implementa fedelmente.

---

## 3. Architettura di MediaPipe Face Mesh

MediaPipe Face Mesh utilizza una pipeline a **due stadi**:

```
Frame RGB (640×480)
     │
     ▼
┌─────────────┐
│  BlazeFace  │  ← Rete leggera: rileva il bounding box del viso (~1ms)
└─────────────┘
     │ ROI (Region of Interest)
     ▼
┌─────────────┐
│  FaceMesh   │  ← Rete di rifinitura: posiziona i 468 landmark 3D (~5ms)
└─────────────┘
     │
     ▼
468 NormalizedLandmark (x, y, z) ∈ [0.0, 1.0]
```

**Modalità video** (`static_image_mode=False`): attiva un tracker Kalman tra frame consecutivi. Anziché rieseguire BlazeFace ogni frame, il tracker predice la posizione del viso, riducendo il costo computazionale e migliorando la fluidità.

---

## 4. Indici dei Landmark Utilizzati

### 4.1 Occhi — Formula EAR

Ogni occhio è descritto da **6 landmark** nell'ordine di Soukupová & Čech:

```
         p2 ------- p3
        /               \
  p1 ─────────────────────── p4
        \               /
         p6 ------- p5
```

| Punto | Occhio Destro (idx) | Occhio Sinistro (idx) | Ruolo |
|---|---|---|---|
| p1 | 33  | 362 | Angolo esterno |
| p2 | 160 | 385 | Alto-esterno (palpebra sup.) |
| p3 | 158 | 387 | Alto-interno (palpebra sup.) |
| p4 | 133 | 263 | Angolo interno |
| p5 | 153 | 373 | Basso-interno (palpebra inf.) |
| p6 | 144 | 380 | Basso-esterno (palpebra inf.) |

### 4.2 Bocca — Formula MAR

La bocca è descritta da **8 landmark** del contorno interno delle labbra:

```
        A ─── B ─── C         (labbro superiore)
       /                 \
      G                   H   (angoli)
       \                 /
        D ─── E ─── F         (labbro inferiore)
```

| Punto | Landmark idx | Ruolo |
|---|---|---|
| G | 78  | Angolo sinistro (sinistra soggetto) |
| H | 308 | Angolo destro |
| A | 82  | Labbro sup. sinistra |
| D | 87  | Labbro inf. sinistra |
| B | 13  | Labbro sup. centro |
| E | 14  | Labbro inf. centro |
| C | 312 | Labbro sup. destra |
| F | 317 | Labbro inf. destra |

---

## 5. Formule Matematiche

### 5.1 Eye Aspect Ratio (EAR)

$$EAR = \frac{||p_2 - p_6|| + ||p_3 - p_5||}{2 \cdot ||p_1 - p_4||}$$

dove $||\cdot||$ è la **distanza euclidea** (norma L2), calcolata con `np.linalg.norm`.

**Proprietà chiave:**
- **Invarianza alla scala**: il denominatore normalizza per la larghezza dell'occhio → EAR è indipendente dalla distanza soggetto-camera.
- **Occhio aperto**: EAR ≈ 0.25–0.35 (varia per persona).
- **Occhio chiuso**: EAR → 0.
- **Battito di ciglia**: breve picco verso 0 (< 400 ms ≈ 12 frame a 30 FPS).
- **Colpo di sonno**: EAR < soglia per un intervallo prolungato (≥ 15 frame).

### 5.2 Mouth Aspect Ratio (MAR)

$$MAR = \frac{||A - D|| + ||B - E|| + ||C - F||}{2 \cdot ||G - H||}$$

**Proprietà chiave:**
- **Bocca chiusa**: MAR ≈ 0.0–0.3.
- **Bocca aperta (sbadiglio)**: MAR > 0.65 (MAR_THRESHOLD).
- Tre coppie verticali invece di una sola → robustezza ad aperture asimmetriche.

### 5.3 EAR Medio

$$EAR_{avg} = \frac{EAR_{right} + EAR_{left}}{2}$$

Riduce i falsi positivi causati da asimmetrie fisiologiche o occlusioni parziali.

---

## 6. File Modificati

### `src/detector.py` — Modulo B (NUOVO)

Struttura interna in 4 sezioni:

| Sezione | Contenuto |
|---|---|
| **1. Indici Landmark** | Costanti `RIGHT_EYE_LANDMARKS`, `LEFT_EYE_LANDMARKS`, `MOUTH_LANDMARKS` e contorni visuali |
| **2. Classe `FaceDetector`** | Wrapper MediaPipe: `__init__`, `process_frame`, `extract_eye_coords`, `extract_mouth_coords`, `close` |
| **3. Funzioni Geometriche** | `compute_ear`, `compute_mar`, `compute_avg_ear` |
| **4. Funzioni di Visualizzazione** | `draw_eye_contours`, `draw_mouth_contour`, `draw_metrics_overlay`, `draw_no_face_warning` |

### `src/main.py` — Aggiornato (Modulo A + B)

Modifiche apportate:

1. **Import aggiunto**: `import detector`
2. **Fase 2 aggiunta** prima del loop: inizializzazione `FaceDetector`
3. **Sostituzione placeholder Modulo B**: pipeline completa di rilevamento
4. **Placeholder Modulo C** aggiornato con i punti di integrazione futuri
5. **Blocco finally**: aggiunta `face_detector.close()` prima di `release_resources(cap)`
6. **Titolo finestra** aggiornato: `"Modulo A+B (Landmark & EAR/MAR)"`

---

## 7. Visualizzazione Diagnostica in Tempo Reale

Il frame annotato mostra:

| Elemento | Colore | Significato |
|---|---|---|
| Contorno occhi | 🟢 Verde | EAR ≥ soglia (occhi aperti) |
| Contorno occhi | 🔴 Rosso | EAR < soglia (occhi chiusi!) |
| Contorno bocca | 🔵 Ciano | MAR ≤ soglia (bocca chiusa) |
| Contorno bocca | 🟠 Arancione | MAR > soglia (bocca aperta!) |
| Testo EAR/MAR | Adattivo | Valore numerico in tempo reale |
| Banner rosso | ⚠️ Avviso | Nessun viso rilevato nel frame |

---

## 8. Come Avviare (Modulo A + B)

```bash
# Dalla root del progetto
python3 src/main.py
```

**Output atteso in console:**
```
[INFO] Webcam inizializzata correttamente.
       Risoluzione effettiva: 640x480 px
       FPS effettivi:         30.0
[INFO] MediaPipe Face Mesh inizializzato.
       max_num_faces=1 | detection_conf=0.5 | tracking_conf=0.5 | refine_landmarks=True
[INFO] Sistema avviato. Premi 'q' per uscire.
```

---

## 9. Punti di Integrazione per i Moduli Successivi

```
main()
  └── while True:
        ├── cap.read()                                ← Modulo A ✅
        ├── preprocess_frame()                        ← Modulo A ✅
        ├── face_detector.process_frame(frame_rgb)    ← Modulo B ✅
        ├── extract_eye_coords() / extract_mouth_coords()  ← Modulo B ✅
        ├── compute_ear() / compute_mar()             ← Modulo B ✅
        ├── draw_*() (annotazioni frame)              ← Modulo B ✅
        ├── ear_buffer.append(ear) + soglia deque     ← Modulo C (prossimo)
        ├── logica allarmi audio/visivi               ← Modulo C
        └── logging CSV con timestamp                 ← Modulo D
```

---

## 10. Compatibilità Cross-Platform

| Aspetto | Soluzione adottata |
|---|---|
| Nessun path hardcoded | Coordinate pixel calcolate a runtime, nessun file I/O in questo modulo |
| Nessuna dipendenza OS-specifica | `mediapipe`, `numpy`, `cv2` sono multipiattaforma |
| Audio/allarmi | Non presenti (gestiti nel Modulo C con rilevamento `platform`) |

Testato su: **macOS 14 (Apple Silicon M-series)**  
Target di valutazione: **Windows 10/11 (x86-64)**
