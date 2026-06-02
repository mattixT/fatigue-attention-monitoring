# Guida al Detector — Cosa vedi a schermo e come funziona

**Progetto:** Driver Fatigue & Attention Monitoring  
**File di riferimento:** `src/detector.py`, `src/config.py`  
**Data:** 02/06/2026

---

## Panoramica del sistema

Quando esegui `python3 src/main.py`, si apre una finestra con il feed della tua webcam. In tempo reale, il sistema:

1. Rileva il tuo viso con **MediaPipe FaceLandmarker** (478 punti facciali 3D)
2. Calcola **5 metriche** su ogni frame (~30 al secondo)
3. Disegna annotazioni colorate direttamente sul video

La finestra si chiude premendo **`q`** sulla tastiera (con il focus sulla finestra video).

---

## Mappa del frame annotato

```
┌─────────────────────────────────────────────────────────────┐
│  ┌──────────────┐                    ┌─────────────────────┐ │
│  │ EAR: 0.312   │                    │ Roll:  +2.1°        │ │
│  │ MAR: 0.142   │                    │ Pitch: -8.3°        │ │
│  └──────────────┘                    │ Yaw:   +5.7°        │ │
│  ┌──────────────────────────────┐    └─────────────────────┘ │
│  │ SGUARDO: DRITTO              │                             │
│  │ Gaze ratio: 0.498            │                             │
│  └──────────────────────────────┘                             │
│                                                               │
│         (contorni occhi e bocca colorati)                     │
│                   ↑ frecce 3D sul naso                        │
│                                                               │
└─────────────────────────────────────────────────────────────┘
```

---

## 1. EAR — Eye Aspect Ratio (chiusura degli occhi)

### Dove si trova
In alto a sinistra, prima riga: `EAR: 0.312`

### Cos'è
L'EAR misura **quanto sono aperti gli occhi**. È un numero puro (senza unità), calcolato con questa formula geometrica:

```
EAR = ( ||p2-p6|| + ||p3-p5|| ) / ( 2 × ||p1-p4|| )
```

dove p1–p6 sono 6 punti facciali attorno all'occhio (3 in alto, 3 in basso, 1 per angolo).  
Il risultato è la media tra occhio destro e sinistro.

### Come interpretarlo

| Valore EAR | Significato |
|---|---|
| `0.25 – 0.35` | Occhi aperti (stato normale) |
| `< 0.25` | Occhi chiusi o quasi chiusi |
| `≈ 0.00` | Occhi completamente chiusi |

### Colore del testo
- 🟢 **Verde** → EAR ≥ 0.25 (soglia `EAR_THRESHOLD` in `config.py`): occhi aperti
- 🔴 **Rosso** → EAR < 0.25: occhi chiusi

### Colore dei contorni degli occhi
Stesso criterio: il bordo disegnato attorno agli occhi diventa **rosso** quando l'EAR scende sotto soglia.

### Perché è utile
Un battito di ciglia dura 150–400 ms (< 12 frame a 30 FPS): l'EAR scende e risale rapidamente.  
Un **colpo di sonno** invece mantiene l'EAR basso per molti frame consecutivi.  
Il Modulo C userà questa distinzione tramite un buffer temporale.

---

## 2. MAR — Mouth Aspect Ratio (apertura della bocca)

### Dove si trova
In alto a sinistra, seconda riga: `MAR: 0.142`

### Cos'è
Il MAR misura **quanto è aperta la bocca**, con una formula analoga all'EAR ma con 8 punti delle labbra (3 coppie verticali, 1 coppia orizzontale per normalizzare):

```
MAR = ( ||A-D|| + ||B-E|| + ||C-F|| ) / ( 2 × ||G-H|| )
```

dove A/B/C sono punti del labbro superiore, D/E/F del labbro inferiore, e G/H sono gli angoli della bocca.

### Come interpretarlo

| Valore MAR | Significato |
|---|---|
| `0.0 – 0.3` | Bocca chiusa (normale) |
| `0.3 – 0.65` | Bocca socchiusa (parlare, respirare) |
| `> 0.65` | Bocca aperta → possibile sbadiglio |

### Colore del testo
- 🟢 **Verde** → MAR ≤ 0.65 (soglia `MAR_THRESHOLD` in `config.py`): bocca chiusa
- 🟠 **Arancione** → MAR > 0.65: bocca aperta

### Colore del contorno della bocca
- 🔵 **Ciano** → bocca chiusa
- 🟠 **Arancione** → bocca aperta

---

## 3. Frecce 3D sul naso — Head Pose Estimation

### Dove si trovano
Tre frecce colorate che partono dalla punta del naso e si proiettano nello spazio.

### Cosa rappresentano
Mostrano **l'orientamento stimato della testa** nello spazio 3D rispetto alla camera:

| Colore | Asse | Direzione |
|---|---|---|
| 🔴 **Rosso** | X | Verso destra nel sistema del viso |
| 🟢 **Verde** | Y | Verso il basso nel sistema camera |
| 🔵 **Blu** | Z | Verso la camera (fuori dallo schermo) |

### Come funziona (algoritmo)
Il sistema usa **`cv2.solvePnP`** (Perspective-n-Point):

1. Prende 6 landmark del tuo viso nel frame 2D: naso, mento, angoli degli occhi, angoli della bocca.
2. Li confronta con le coordinate 3D note di quegli stessi punti su un modello canonico del viso umano (misure antropometriche medie in mm).
3. Risolve il sistema: *"Quale rotazione e traslazione della testa spiegano meglio la differenza tra il modello 3D e ciò che vedo nel frame 2D?"*
4. Il risultato è un **vettore di rotazione** (Rodrigues), convertito in matrice di rotazione 3×3, da cui si estraggono gli angoli di Eulero.

Se la testa è dritta, le tre frecce puntano tutte in avanti. Se inclini la testa, le frecce ruotano di conseguenza.

---

## 4. Roll / Pitch / Yaw — Angoli di Eulero

### Dove si trovano
In alto a destra: tre righe con i valori numerici in gradi.

### Cos'è ciascun angolo

#### Roll (inclinazione laterale)
```
Roll: +2.1°
```
Misura quanto la testa è **inclinata di lato** (come quando si poggia la testa sulla spalla).

- `Roll ≈ 0°` → testa dritta
- `Roll positivo` → inclinata verso destra
- `Roll negativo` → inclinata verso sinistra
- **Soglia:** `±20°` (configurabile come `ROLL_THRESHOLD`)

**Segnale di allerta:** testa che cade lateralmente = tipico segnale di addormentamento progressivo.

---

#### Pitch (inclinazione verticale)
```
Pitch: -8.3°
```
Misura quanto la testa è **abbassata o alzata**.

- `Pitch ≈ 0°` → sguardo dritto orizzontale
- `Pitch negativo` → testa abbassata (mento verso il petto)
- `Pitch positivo` → testa alzata (mento verso l'alto)
- **Soglia:** `< -12°` (configurabile come `PITCH_THRESHOLD`)

**Segnale di allerta:** testa che si abbassa progressivamente = colpo di sonno avanzato o persona che guarda il telefono sul grembo.

---

#### Yaw (rotazione orizzontale)
```
Yaw: +5.7°
```
Misura quanto la testa è **ruotata a destra o sinistra** (come quando si guarda di lato).

- `Yaw ≈ 0°` → testa rivolta verso la camera
- `Yaw positivo` → testa ruotata verso destra (dal punto di vista della camera)
- `Yaw negativo` → testa ruotata verso sinistra
- **Soglia:** `±25°` (configurabile come `YAW_THRESHOLD`)

**Segnale di allerta:** rotazione eccessiva = guidatore distratto (guarda i passeggeri, gli specchietti laterali, o un oggetto fuori dalla carreggiata).

---

### Colori degli angoli

Il colore di ogni valore cambia gradualmente in base alla distanza dalla soglia:

| Colore | Significato |
|---|---|
| 🟢 Verde | Angolo nella norma (< 80% della soglia) |
| 🟠 Arancione | Angolo vicino alla soglia (tra 80% e 100%) |
| 🔴 Rosso | Soglia superata → segnale di allerta |

---

## 5. Sguardo / Gaze Direction

### Dove si trova
Sotto EAR e MAR, lato sinistro:
```
SGUARDO: DRITTO
Gaze ratio: 0.498
```

### Cos'è il Gaze Ratio verticale
Misura **dove sta guardando la persona** in verticale, calcolando la posizione del centro dell'iride rispetto ai bordi delle palpebre:

```
Gaze Ratio = (posizione_iride_y - bordo_palpebra_superiore_y)
             ────────────────────────────────────────────────
             (bordo_palpebra_inferiore_y - bordo_palpebra_superiore_y)
```

È un valore tra 0 e 1 (approssimativamente):
- `0.0` = iride completamente in alto (guarda verso l'alto)
- `0.5` = iride al centro (sguardo dritto)
- `1.0` = iride completamente in basso (guarda verso il basso)

Il valore mostrato a schermo è la **media tra i due occhi** (occhio destro + sinistro / 2).

### Landmark usati
Il sistema usa i **landmark dell'iride** (indici 468 e 473) inclusi nel modello `face_landmarker.task`:
- `468` = centro iride destra
- `473` = centro iride sinistra

Più i landmark dei bordi centrali delle palpebre:
- `159` / `386` = bordo palpebra superiore (occhio dx / sx)
- `145` / `374` = bordo palpebra inferiore (occhio dx / sx)

### Come interpretarlo

| Gaze Ratio | Etichetta a schermo | Colore |
|---|---|---|
| `< 0.30` | `SGUARDO: SU` | 🟠 Arancione |
| `0.30 – 0.68` | `SGUARDO: DRITTO` | 🟢 Verde |
| `> 0.68` | `SGUARDO: GIU' (telefono?)` | 🔴 Rosso |

**Soglia configurabile:** `GAZE_DOWN_THRESHOLD = 0.68` in `config.py`

### Perché è utile
Uno sguardo persistentemente verso il basso, combinato con un pitch negativo (testa abbassata), è un forte indicatore dell'uso del telefono sul grembo. Il Modulo C potrà combinare questi due segnali per ridurre i falsi positivi.

---

## Riepilogo di tutti i segnali calcolati per frame

| Segnale | Tipo | Soglia | Indica |
|---|---|---|---|
| `ear` | float [0–1] | < 0.25 | Occhi chiusi |
| `mar` | float [0–∞] | > 0.65 | Bocca aperta / sbadiglio |
| `roll` | gradi [−180°, +180°] | \|roll\| > 20° | Testa inclinata lateralmente |
| `pitch` | gradi [−90°, +90°] | < −12° | Testa abbassata |
| `yaw` | gradi [−180°, +180°] | \|yaw\| > 25° | Testa ruotata (distrazione) |
| `gaze_vert_avg` | float [0–1] | > 0.68 | Sguardo verso il basso |

Tutti questi valori sono disponibili ogni frame nel `main.py` e saranno passati al **Modulo C** (buffer temporale) per la logica di allarme definitiva.

---

## Avviso "VISO NON RILEVATO"

Se il banner rosso con scritta bianca appare al centro in alto, significa che MediaPipe non ha trovato nessun viso nel frame corrente. Può succedere se:
- Sei fuori campo dalla webcam
- La luce è insufficiente
- Il volto è parzialmente coperto o di profilo estremo (> 90° di yaw)

In questo caso tutte le metriche vengono resettate a valori neutri (`ear=0`, `mar=0`, `gaze=0.5`, ecc.) e nessun allarme viene generato.

---

## Tutti i parametri modificabili

Tutti i valori soglia si trovano in `src/config.py`. Modificarli lì è sufficiente: si propagano automaticamente all'intero sistema.

| Costante | Valore default | Effetto |
|---|---|---|
| `EAR_THRESHOLD` | `0.25` | Sensibilità chiusura occhi |
| `MAR_THRESHOLD` | `0.65` | Sensibilità apertura bocca |
| `ROLL_THRESHOLD` | `20.0°` | Tolleranza inclinazione laterale |
| `PITCH_THRESHOLD` | `-12.0°` | Tolleranza abbassamento testa |
| `YAW_THRESHOLD` | `25.0°` | Tolleranza rotazione orizzontale |
| `GAZE_DOWN_THRESHOLD` | `0.68` | Sensibilità sguardo verso il basso |
| `EAR_CONSEC_FRAMES` | `15` | Frame consecutivi per colpo di sonno |
| `MAR_CONSEC_FRAMES` | `20` | Frame consecutivi per sbadiglio |
