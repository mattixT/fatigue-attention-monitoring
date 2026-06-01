# Modulo A — Acquisizione e Pre-processing del Video

**Progetto:** Driver Fatigue & Attention Monitoring  
**Esame:** AI-Lab  
**Data di implementazione:** 01/06/2026  
**File coinvolti:** `src/main.py`, `src/config.py`, `requirements.txt`

---

## 1. Obiettivo del Modulo

Il Modulo A costituisce il **punto di ingresso** dell'intera pipeline di monitoraggio.
Ha tre responsabilità fondamentali:

1. **Apertura della webcam** tramite OpenCV e configurazione della risoluzione/FPS.
2. **Lettura continua dei frame** in un loop (`while True`) con gestione degli errori di acquisizione.
3. **Pre-processing di ogni frame**: ridimensionamento alla risoluzione target e conversione dello spazio colore da BGR (OpenCV) a RGB (MediaPipe).

Senza questo modulo, nessun dato visivo raggiunge i moduli successivi.

---

## 2. File Modificati e Loro Ruolo

### `src/config.py` — Configurazione Centralizzata

Contiene **tutte le costanti configurabili** del progetto, suddivise per modulo di appartenenza.
Modificare un parametro qui si propaga automaticamente all'intero sistema.

| Costante | Tipo | Valore Default | Significato |
|---|---|---|---|
| `CAMERA_INDEX` | `int` | `0` | Indice della webcam (0 = prima disponibile) |
| `FRAME_WIDTH` | `int` | `640` | Larghezza del frame in pixel |
| `FRAME_HEIGHT` | `int` | `480` | Altezza del frame in pixel (formato VGA 4:3) |
| `FRAME_RATE_TARGET` | `int` | `30` | FPS richiesti alla webcam |
| `EAR_THRESHOLD` | `float` | `0.25` | Soglia chiusura occhio (da letteratura: Soukupová & Čech, 2016) |
| `MAR_THRESHOLD` | `float` | `0.65` | Soglia apertura bocca (sbadiglio) |
| `EAR_CONSEC_FRAMES` | `int` | `15` | Frame consecutivi con EAR basso → colpo di sonno (~0.5s a 30 FPS) |
| `MAR_CONSEC_FRAMES` | `int` | `20` | Frame consecutivi con MAR alto → sbadiglio confermato |
| `DATA_OUTPUT_DIR` | `str` | `"data"` | Cartella di output per i CSV (Modulo D) |
| `CSV_FILENAME` | `str` | `"session_log.csv"` | Nome del file di log della sessione |

---

### `src/main.py` — Pipeline di Acquisizione

Contiene il loop principale e tre funzioni distinte, ognuna con docstring completa.

#### `initialize_camera(camera_index, width, height, fps) → cv2.VideoCapture`

- Apre il dispositivo video all'indice specificato con `cv2.VideoCapture(camera_index)`.
- Imposta larghezza, altezza e FPS usando le costanti `CAP_PROP_*` di OpenCV.
- Verifica con `cap.isOpened()` che la webcam sia accessibile: se non lo è, termina il programma con `sys.exit(1)` stampando un messaggio d'errore chiaro.
- Stampa a console la risoluzione e i FPS **effettivi** letti dal dispositivo (possono differire dai valori richiesti per limiti hardware).

#### `preprocess_frame(frame) → tuple[np.ndarray, np.ndarray]`

- Ridimensiona il frame alla risoluzione target con `cv2.resize(..., interpolation=cv2.INTER_AREA)`.
  - `INTER_AREA` è l'algoritmo di interpolazione ottimale per il downscaling: preserva meglio i dettagli rispetto a `INTER_LINEAR`.
- Converte il frame da **BGR → RGB** con `cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)`.
  - **Perché è necessario:** OpenCV usa BGR per ragioni storiche (convenzione anni '90), MediaPipe si aspetta RGB. Senza questa conversione i canali risultano invertiti e il Face Mesh funziona in modo non affidabile.
- Restituisce **entrambe** le versioni: `frame_bgr` per il rendering a schermo, `frame_rgb` per l'inferenza con MediaPipe.

#### `release_resources(cap) → None`

- Chiama `cap.release()` per liberare l'accesso hardware alla webcam.
- Chiama `cv2.destroyAllWindows()` per chiudere tutte le finestre GUI aperte da OpenCV.
- È invocata nel blocco `finally` del `main()`, garantendo l'esecuzione anche in caso di eccezione non gestita.

#### `main() → None`

- Chiama `initialize_camera()` con i parametri da `config.py`.
- Esegue il loop `while True` con `cap.read()`:
  - Controlla `ret` (booleano di successo lettura).
  - Chiama `preprocess_frame()` ad ogni iterazione.
  - Visualizza il frame con `cv2.imshow()`.
  - Esce se l'utente preme il tasto `q` (`cv2.waitKey(1) & 0xFF == ord('q')`).
- Contiene **4 blocchi placeholder commentati** che segneranno i punti di integrazione per i Moduli B, C e D.
- Usa `try/finally` per garantire sempre `release_resources()`.

---

### `requirements.txt` — Dipendenze

| Libreria | Versione Minima | Versione Installata | Utilizzo |
|---|---|---|---|
| `opencv-python` | ≥ 4.8.0 | 4.13.0 | Acquisizione webcam, rendering, conversione colore |
| `mediapipe` | ≥ 0.10.0 | 0.10.35 | Face Mesh 468 landmark 3D (Modulo B) |
| `numpy` | ≥ 1.24.0 | 2.0.2 | Calcoli vettoriali EAR/MAR (Modulo B) |
| `scikit-learn` | ≥ 1.3.0 | 1.6.1 | Classificatore ML: Random Forest / SVM (Approccio 2) |
| `matplotlib` | ≥ 3.7.0 | 3.9.4 | Grafici accuratezza per la relazione finale (Modulo D) |
| `scipy` | (dipendenza) | 1.13.1 | Distanze euclidee (Modulo B) |

Installazione:
```bash
pip3 install -r requirements.txt
```

---

## 3. Scelte Progettuali e Motivazioni

### Risoluzione 640×480 (VGA)
Compromesso tra qualità visiva e carico computazionale. A questa risoluzione MediaPipe Face Mesh mantiene >25 FPS su hardware non dedicato (MacBook Air M-series, PC Windows mid-range), garantendo una pipeline reattiva.

### `INTER_AREA` per il ridimensionamento
L'interpolazione `INTER_AREA` è matematicamente equivalente a una media pesata dei pixel nell'area sorgente. Per operazioni di downscaling (riduzione dimensioni) produce artefatti minimi rispetto a `INTER_LINEAR` o `INTER_NEAREST`.

### Separazione `frame_bgr` / `frame_rgb`
Restituire entrambe le versioni evita di eseguire la conversione due volte (una per MediaPipe, una per OpenCV) ad ogni frame, ottimizzando il throughput del loop.

### `try/finally` nel loop principale
Garantisce che `cap.release()` venga sempre chiamato, anche in caso di `KeyboardInterrupt` (Ctrl+C) o eccezioni runtime. Senza questo, la webcam rimarrebbe "occupata" e inaccessibile ad altre applicazioni dopo la chiusura del processo.

---

## 4. Compatibilità Cross-Platform

| Aspetto | Soluzione adottata |
|---|---|
| Nessun path hardcoded | I percorsi futuri useranno `pathlib.Path` (Modulo D) |
| Nessuna dipendenza OS-specifica | `cv2`, `numpy`, `mediapipe` sono multipiattaforma |
| Audio/allarmi | Non presenti in questo modulo (verranno gestiti nel Modulo C con rilevamento `platform`) |

Testato su: **macOS 14 (Apple Silicon M-series)**  
Target di valutazione: **Windows 10/11 (x86-64)**

---

## 5. Come Avviare il Modulo A

```bash
# Dalla root del progetto
python3 src/main.py
```

**Output atteso in console:**
```
[INFO] Webcam inizializzata correttamente.
       Risoluzione effettiva: 640x480 px
       FPS effettivi:         30.0
[INFO] Sistema avviato. Premi 'q' per uscire.
```

Si apre una finestra GUI con il feed della webcam.  
Premere **`q`** per uscire in modo pulito.

---

## 6. Punti di Integrazione per i Moduli Successivi

I blocchi `[PLACEHOLDER]` in `main.py` indicano esattamente dove i moduli futuri si innestano nella pipeline:

```
main()
  └── while True:
        ├── cap.read()                          ← Modulo A ✅
        ├── preprocess_frame()                  ← Modulo A ✅
        ├── face_mesh.process(frame_rgb)         ← Modulo B (prossimo)
        ├── calcola EAR/MAR + buffer deque       ← Modulo B + C
        ├── logica allarmi                       ← Modulo C
        └── logging CSV                          ← Modulo D
```
