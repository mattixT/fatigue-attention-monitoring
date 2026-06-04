# Modulo D — Logging e Raccolta Dati per il Training ML

**File di riferimento:** `src/logger.py`  
**Integrazione:** `src/main.py`  
**Output:** `data/session_YYYYMMDD_HHMMSS[_<label>].csv`  
**Data:** 03/06/2026  
**Ultima modifica:** 04/06/2026 — aggiunta modalità mini-sessione mono-label

---

## Scopo del Modulo D

Il Modulo D implementa il sistema di **raccolta dati etichettati** necessari per addestrare il classificatore del Modulo C — Approccio 2 (Random Forest).

Ogni volta che esegui il sistema, viene generato automaticamente un file CSV nella cartella `data/` con tutte le metriche calcolate dai Moduli B e C, più un'**etichetta manuale** che classifica lo stato del guidatore in quel momento.

Questi CSV sono il **dataset di training**: senza di essi, non è possibile addestrare né valutare alcun modello ML.

---

## Come funziona la raccolta dati

Sono disponibili **due modalità** di sessione. Entrambe producono file CSV compatibili al 100% per il training del Random Forest.

---

### Modalità 1 — Sessione Completa (multi-label)

Avvia il sistema senza argomenti e alterna le label manualmente durante la registrazione:

```bash
python3 src/main.py
```

File prodotto:
```
data/session_20260604_143000.csv
```

Durante la sessione premi i tasti numerici **mentre guardi la webcam** per indicare lo scenario:

| Tasto | Etichetta | Scenario da simulare |
|---|---|---|
| **`0`** | `normal` | Guida attenta: sguardo dritto, occhi aperti, postura corretta |
| **`1`** | `drowsy` | Colpo di sonno: chiudi gli occhi per 2-3 secondi, lascia cadere la testa |
| **`2`** | `distracted` | Distrazione: guarda in basso (simula telefono) oppure gira la testa di 35°+ |
| **`3`** | `yawn` | Sbadiglio: apri vistosamente la bocca per 1-2 secondi |

---

### Modalità 2 — Mini-sessione Mono-label ⭐ (consigliata per raccolta rapida)

Passa l'argomento `--label` per bloccare la sessione su un'unica etichetta. Utile quando hai solo pochi minuti e vuoi concentrarti su un singolo comportamento.

```bash
# Forma numerica
python3 src/main.py --label 0    # solo "normal"
python3 src/main.py --label 1    # solo "drowsy"
python3 src/main.py --label 2    # solo "distracted"
python3 src/main.py --label 3    # solo "yawn"

# Forma testuale (equivalente)
python3 src/main.py --label normal
python3 src/main.py --label drowsy
python3 src/main.py --label distracted
python3 src/main.py --label yawn
```

File prodotto — il nome include automaticamente il suffisso della label:
```
data/session_20260604_143000_drowsy.csv
data/session_20260604_150000_normal.csv
...
```

In questa modalità:
- La label è **bloccata** per tutta la sessione (i tasti 0-3 vengono ignorati con un avviso)
- Il banner in basso mostra `[LOCKED]` per ricordare che non è modificabile:
  ```
  [REC] Label: 1-DROWSY [LOCKED]   frames: 847
  ```
- Puoi terminare normalmente con `q`

> **Perché funziona con il Random Forest?**  
> Il trainer ML legge tutti i CSV nella cartella `data/` e li concatena in un unico DataFrame con `pandas.concat()`. Che i dati provengano da file separati o da un unico file multisessione non fa differenza: quello che conta è la colonna `label` in ogni riga.

---

### Confronto tra le due modalità

| | Sessione Completa | Mini-sessione Mono-label |
|---|---|---|
| **Comando** | `python3 src/main.py` | `python3 src/main.py --label X` |
| **Nome file** | `session_YYYYMMDD_HHMMSS.csv` | `session_YYYYMMDD_HHMMSS_<label>.csv` |
| **Label** | Cambia con tasti 0-3 | Fissa, tasti bloccati |
| **Tempo richiesto** | ~20 min per tutte le label | ~5 min per label |
| **Quando usarla** | Sessione unica completa | Quando si ha poco tempo |

---

### Fine sessione
Premi `q` per chiudere. Il sistema stampa automaticamente le statistiche:

```
============================================================
[MODULO D] SESSIONE DI LOGGING TERMINATA
============================================================
  File salvato:     data/session_20260604_143000_drowsy.csv
  Modalità:         MONO-LABEL (DROWSY)
  Durata sessione:  4.8 secondi
  Frame totali:     847
  FPS medio:        29.6

  Distribuzione dei campioni per etichetta:
    [0] normal       →      0 frame (  0.0%)
    [1] drowsy       →    847 frame (100.0%)  ██████████████████████████████████████████████████
    [2] distracted   →      0 frame (  0.0%)
    [3] yawn         →      0 frame (  0.0%)
============================================================
```

---

## Struttura del file CSV

Ogni riga del CSV rappresenta **un frame** (un campione di training). Le 19 colonne sono:

### Metadati
| Colonna | Tipo | Descrizione |
|---|---|---|
| `timestamp_ms` | float | Millisecondi trascorsi dall'inizio della sessione |
| `face_detected` | 0/1 | 1 se il viso è stato rilevato, 0 altrimenti |

### Feature Geometriche (Modulo B)
| Colonna | Tipo | Range | Descrizione |
|---|---|---|---|
| `ear_left` | float | 0.0 – 0.5 | EAR occhio sinistro |
| `ear_right` | float | 0.0 – 0.5 | EAR occhio destro |
| `ear_mean` | float | 0.0 – 0.5 | Media EAR (usata per il rilevamento sonno) |
| `mar` | float | 0.0 – 2.0+ | Mouth Aspect Ratio |
| `roll` | float | -180° – +180° | Inclinazione laterale della testa |
| `pitch` | float | -90° – +90° | Inclinazione verticale (neg. = abbassata) |
| `yaw` | float | -180° – +180° | Rotazione orizzontale della testa |
| `gaze_vert` | float | 0.0 – 1.0 | Sguardo verticale (>0.68 = guardare in basso) |
| `gaze_horiz` | float | 0.0 – 1.0 | Sguardo orizzontale (0.5 = centro) |

### Feature Temporali (Modulo C)
| Colonna | Tipo | Descrizione |
|---|---|---|
| `ear_consec` | int | Frame consecutivi con EAR sotto soglia |
| `mar_consec` | int | Frame consecutivi con MAR sopra soglia |
| `distraction_consec` | int | Frame consecutivi con testa/sguardo distratto |
| `fatigue_alarm` | 0/1 | 1 se l'allarme fatica è attivo |
| `yawn_alarm` | 0/1 | 1 se l'allarme sbadiglio è attivo |
| `distraction_alarm` | 0/1 | 1 se l'allarme distrazione è attivo |

### Ground Truth (Etichetta Manuale)
| Colonna | Tipo | Descrizione |
|---|---|---|
| `label` | 0/1/2/3 | Etichetta numerica della classe |
| `label_name` | stringa | Nome testuale (normal, drowsy, distracted, yawn) |

---

## Protocollo consigliato per la raccolta dati

Usate le **mini-sessioni mono-label** per massimizzare la flessibilità: ogni membro del gruppo può registrare i propri dati in 4 sessioni brevi separate, anche in momenti diversi.

### Strategia rapida: 4 mini-sessioni da ~5 minuti

```bash
# Sessione 1: comportamento normale (~5 min)
python3 src/main.py --label normal

# Sessione 2: fatica (~5 min)
python3 src/main.py --label drowsy

# Sessione 3: distrazione (~5 min)
python3 src/main.py --label distracted

# Sessione 4: sbadiglio (~5 min)
python3 src/main.py --label yawn
```

| Mini-sessione | Durata | Cosa fare |
|---|---|---|
| **Normal** | 5 min | Guardate dritto la webcam, comportamento naturale |
| **Drowsy** | 5 min | Alternate: occhi chiusi 2-3s, poi aperti; ogni 30s abbassate la testa |
| **Distracted** | 5 min | Alternate: testa girata 40°+ per 3s, poi dritti; ogni 30s guardate in basso |
| **Yawn** | 5 min | Sbadigliate ogni 10-15 secondi in modo vistoso |

> **Nota:** Per la sessione `yawn`, è normale avere meno frame "attivi": i frame tra uno sbadiglio e l'altro vengono comunque registrati con `label=3`, il che aiuta il modello a imparare la transizione pre/post-sbadiglio.

### Stima del dataset con 4 persone × 4 mini-sessioni × 5 min × 30 FPS ≈ 144.000 frame totali

Il dataset risultante sarà sufficiente per addestrare un Random Forest robusto con cross-validation.

---

## Dove si trovano i file e come usarli

```
fatigue-attention-monitoring/
├── data/
│   ├── session_20260603_102305.csv    ← sessione persona 1
│   ├── session_20260603_143812.csv    ← sessione persona 2
│   ├── session_20260604_090215.csv    ← sessione persona 3
│   └── session_20260604_112033.csv    ← sessione persona 4
└── src/
    └── ml_trainer.py                  ← script che legge questi CSV e addestra il modello
```

Lo script di training del Modulo C-2 leggerà **tutti i file CSV** nella cartella `data/` e li concatenerà automaticamente in un unico dataset.

> **Importante:** non modificare manualmente i CSV dopo la registrazione. Il file è già perfettamente formattato per essere letto da `pandas.read_csv()`.

---

## Dettagli tecnici di implementazione

### File CSV con nome univoco
Il nome del file include il timestamp di creazione nel formato `YYYYMMDD_HHMMSS`:
```python
session_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
filename = f"session_{session_timestamp}.csv"
```
Questo evita sovrascritture accidentali tra sessioni diverse.

### Flush periodico su disco
Ogni 150 frame (~5 secondi a 30 FPS), il buffer del file CSV viene forzato su disco:
```python
if session_logger.total_frames % 150 == 0:
    session_logger.flush()
```
In caso di interruzione improvvisa (Ctrl+C, crash, disconnessione webcam), si perdono al massimo 5 secondi di dati.

### Cross-platform con pathlib
Tutti i percorsi vengono costruiti con `pathlib.Path` invece di stringhe fisse con `/` o `\`:
```python
project_root = Path(__file__).parent.parent
data_dir = project_root / config.DATA_OUTPUT_DIR
```
Questo garantisce il corretto funzionamento sia su macOS che su Windows.

### Timestamp relativo alla sessione
Il `timestamp_ms` non è il timestamp Unix assoluto, ma i millisecondi trascorsi dall'inizio della sessione:
```python
timestamp_ms = (time.perf_counter() * 1000.0) - self._session_start_ms
```
Questo rende i CSV direttamente utilizzabili per analisi temporali e grafici senza conversioni aggiuntive.

---

## Esempio di riga CSV generata

```
timestamp_ms,ear_left,ear_right,ear_mean,mar,roll,pitch,yaw,gaze_vert,gaze_horiz,
ear_consec,mar_consec,distraction_consec,fatigue_alarm,yawn_alarm,distraction_alarm,
label,label_name,face_detected

4521.34,0.28341,0.29012,0.28677,0.12043,2.341,-8.231,5.102,0.487,0.511,
0,0,0,0,0,0,0,normal,1

4554.87,0.08211,0.09033,0.08622,0.11891,1.923,-9.102,4.877,0.492,0.508,
3,0,0,0,0,0,1,drowsy,1
```

La seconda riga mostra un momento di fatica: `ear_mean = 0.086` (occhi quasi chiusi), `ear_consec = 3` (già 3 frame consecutivi), `label = 1` (drowsy).

---

## Checklist pre-sessione

Prima di avviare una sessione di raccolta dati, verificate:

- [ ] La webcam è centrata e il viso è ben illuminato
- [ ] Il sistema mostra `STATO: CONDUCENTE ATTENTO` (viso rilevato correttamente)
- [ ] Il banner `[REC] Label: 0-NORMAL` è visibile in basso a sinistra
- [ ] Avete circa 20 minuti di tempo ininterrotto a disposizione
- [ ] Siete seduti in una posizione che simula quella di un guidatore (schiena dritta, webcam all'altezza degli occhi)
